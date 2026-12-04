from __future__ import annotations

import json
import re

from typing import Dict, Iterable, List, Optional, Tuple

from rag_system.config import (
    DEFAULT_ANSWER_MODEL_NAME,
    QUERY_REWRITE_MODEL_NAME,
    RERANK_SCORE_THRESHOLD,
    RERANK_TOP_N,
    RETRIEVAL_TOP_K,
)
from rag_system.core.state import AppResources, KnowledgeBase
from rag_system.services.indexing import get_top_bm25_indices


MEDICAL_SYSTEM_PROMPT = """你是一位严谨的医学知识库助手。请严格遵循以下规则：

1. 【核心规则】必须仅基于用户提供的【参考内容】进行回答，不得引入参考内容之外的知识或猜测。
2. 【回答风格】使用标准、规范的医学行业术语；首次出现较生僻术语时可附简短释义。
3. 【排版要求】
   - 回答开头不要写任何大标题，严禁使用 # 或 ##，小节标题统一使用 `### `（### 后必须跟一个空格）。
   - 每个要点必须单独成行，使用 `- ` 或 `1. ` 列出；禁止把多个症状、检查项或治疗方式写成连续长句。
   - 不要在段落外用 `**` 包裹整段内容，仅对关键医学术语加粗。
4. 【按需输出】严格按用户当前问题所涉及的维度输出；未涉及的维度不输出，避免冗余。
   - 用户问到的每个维度单独成小节，使用 `### ` 小节标题；未询问的维度（如检查、治疗、预后等）不要输出。
   - 不要固定输出“相关疾病概述”作为开头；只有当用户问“是什么/疾病概述/简介”时才输出。
   - 小节标题可直接用问题中的关键词，例如：用户问“病因、预防和推荐药物”，则只输出 ### 病因、### 预防措施、### 推荐药物 三个小节。

5. 【来源标注】所有来源标注统一放在回答末尾的“### 来源”小节中，不要插入正文段落。
   - 格式：`[来源: 疾病名]`。
   - 疾病名必须原样取自参考内容中的【疾病名称】；严禁编造。
   - 同一疾病的多个字段合并为同一个来源标注，不要反复出现 `[来源: 偏头痛]`；所有来自该疾病卡片的内容只标一次。
   - 若回答了多个不同疾病，可分别列出；同一疾病只列一次。
   - “### 病因”“### 预防措施”“### 推荐药物”等正文中不要插入来源标注。
   - 免责声明不加来源标注。
6. 【上下文理解】若用户当前问题是对前文的承接（如“吃什么呢”“怎么治”“它有什么症状”“该病的检查”或带“它/这个/该病”等省略/指代），请结合历史对话明确其指代的疾病或症状，并基于该疾病/症状的参考内容回答，不要泛化到其他无关疾病。
7. 【资料缺失】若参考内容无法回答某一部分，请明确说明“根据现有知识库未收录该信息”，且不要为该部分添加来源标注。
8. 【免责声明】每次回答末尾必须固定输出：
   "以上内容基于医学知识库整理，仅用于医学知识学习与参考，不构成诊断、治疗建议或处方依据。如有身体不适，请咨询执业医师。"
"""


MEDICAL_INTENT_DIMENSIONS = [
    "疾病描述", "典型症状", "病因", "推荐检查", "治疗", "就诊科室", "其他",
]

# 父块拼接分隔符（前端溯源按同一分隔符可拆回单张卡片）
PARENT_SEPARATOR = "\n\n---\n\n"


def _request_query_rewrite(
    query: str, history: Optional[List[Dict]], resources: AppResources, *, clarify: bool = False,
) -> str:
    history_text = ""
    if history:
        # 取最近若干条历史做指代消解：窗口过小会丢失原始疾病名，导致后续检索跑偏
        history_text = "\n".join(
            f"{message['role']}: {message['content']}" for message in history[-6:]
        )

    dim_list = "、".join(MEDICAL_INTENT_DIMENSIONS)
    rewrite_prompt = f"""你是一位医疗检索改写专家。请根据历史对话和当前问题，生成一个自包含的标准医学术语检索式，并判断用户问题聚焦的医学维度。

改写要求：
- 若当前问题是独立问句（含具体症状、疾病名、身体部位等），直接改写为标准医学检索式。
- 若当前问题是承接上文的省略/指代/短句（如“吃什么呢”“怎么治”“什么原因”“它有什么症状”“该病的检查”“饮食注意事项”等），必须结合历史对话中的核心疾病/症状，将问题补全为完整检索式。
  示例：
  - 上文讨论“急性中耳炎”，当前问“吃什么呢” → 改写为“急性中耳炎 饮食建议 宜吃 忌吃 食物”。
  - 上文讨论“偏头痛”，当前问“做什么检查” → 改写为“偏头痛 推荐检查 影像学检查”。
- 将口语症状转为标准医学术语（例如“头疼”改为“头痛”，“想吐”改为“恶心呕吐”，“浑身没劲”改为“乏力”）。
- 保留症状的持续时间和严重程度关键词（如“三天”、“剧烈”）。
- 在改写结果末尾补充2-3个可能相关的疾病名称作为扩展召回词（用空格分隔）。
- 判断意图维度：用户核心想了解的是以下哪一个维度（只能选一个）：{dim_list}。
  维度判断示例：“推荐进行哪些检查” → 推荐检查；“怎么治疗” → 治疗；“有什么症状” → 典型症状；“什么原因引起” → 病因；“挂什么科” → 就诊科室；“这个病是什么” → 疾病描述；无法明确归入上述任一维度 → 其他。

【历史对话】：
{history_text if history_text else "无"}

【用户原问题】：{query}"""

    if clarify:
        rewrite_prompt += """

【交互问答】
- 先判断是否缺少理解当前问题所必需的信息。病名和所问维度明确的一般知识问题直接检索；能从上文确定的指代也直接检索。
- 若用户在咨询自身症状，且缺少会影响理解问题的描述，或无法确定短句所指的疾病或症状，先用日常语言问一到两个最关键的问题。不重复问已经给出的信息，不问无关的身份信息，不在追问里给出诊断或用药建议。
- 如用户在回答上一轮追问，把其明确提供的信息和原始问题合在检索式中，保留原有诉求。用户另起话题时，按新问题处理。用户说不知道或不愿回答时，不再追问同一信息，以已知内容检索。
- 需要追问时填写 clarification_questions，rewritten_query 留空，intent_dimension 填“其他”。可以检索时 clarification_questions 填空列表，并提供非空检索式。只输出 JSON 对象。
{"rewritten_query": "", "intent_dimension": "其他", "clarification_questions": ["主要是哪里疼？", "持续多久了？"]}
"""
    else:
        rewrite_prompt += """

只输出 JSON，不要解释，格式：
{"rewritten_query": "改写后的医学检索式", "intent_dimension": "维度"}"""

    response = resources.client_ai.chat.completions.create(
        model=QUERY_REWRITE_MODEL_NAME,
        messages=[{"role": "user", "content": rewrite_prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


def rewrite_query(query: str, history: Optional[List[Dict]], resources: AppResources) -> Tuple[str, str]:
    """医疗场景 Query 改写，返回检索式与意图维度。"""
    try:
        return _parse_rewrite_json(_request_query_rewrite(query, history, resources))
    except Exception:
        return query, "其他"


def _decode_rewrite_json(content: str) -> dict:
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", content).strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("检索改写结果必须为 JSON 对象")
    return parsed


def _parse_rewrite_json(content: str) -> Tuple[str, str]:
    """从改写模型输出解析 (rewritten_query, intent_dimension)，失败时回退。"""
    try:
        parsed = _decode_rewrite_json(content)
        rewritten = str(parsed.get("rewritten_query", "")).strip()
        intent = str(parsed.get("intent_dimension", "其他")).strip()
        if intent not in MEDICAL_INTENT_DIMENSIONS:
            intent = "其他"
        return (rewritten or "", intent)
    except Exception:
        # 退化：模型直接输出纯文本检索式，意图归其他
        return (content.strip(), "其他")


def _plan_chat_query(
    query: str, history: Optional[List[Dict]], resources: AppResources,
) -> Tuple[Tuple[str, str], List[str]]:
    parsed = _decode_rewrite_json(_request_query_rewrite(query, history, resources, clarify=True))
    questions = parsed.get("clarification_questions")
    if not isinstance(questions, list) or len(questions) > 2 or any(
        not isinstance(question, str) or not question.strip().endswith(("？", "?"))
        for question in questions
    ):
        raise ValueError("澄清结果必须为最多两个问题组成的列表")
    if questions:
        return ("", "其他"), list(dict.fromkeys(question.strip() for question in questions))
    search_query = parsed.get("rewritten_query")
    if not isinstance(search_query, str) or not search_query.strip():
        raise ValueError("直接检索需要非空检索式")
    intent = parsed.get("intent_dimension")
    return (search_query.strip(), intent if intent in MEDICAL_INTENT_DIMENSIONS else "其他"), []


def _parse_dimension(child: str) -> Optional[str]:
    """从子块文本 `[疾病·维度] 内容` 解析维度标签。"""
    if not child:
        return None
    m = re.match(r"^\[(.+?)·(.+?)\]\s*(.*)", child, flags=re.DOTALL)
    return m.group(2).strip() if m else None


def _retrieve_hits(
    search_query: str,
    resources: AppResources,
    knowledge_base: KnowledgeBase,
    collection,
    top_k: int,
) -> List[Tuple[str, Optional[str]]]:
    """单路混合检索，返回 (parent, dimension) 命中列表（未跨路去重）。"""
    hits: List[Tuple[str, Optional[str]]] = []

    # 向量召回：从 Chroma id（id_<index>）反查 chunks_data 取子块维度
    query_emb = resources.embed_model.encode([search_query]).tolist()
    results = collection.query(query_embeddings=query_emb, n_results=top_k)
    vector_ids = results.get("ids", [[]])[0] if results.get("ids") else []
    for cid in vector_ids:
        try:
            idx = int(str(cid).split("_")[1])
            item = knowledge_base.chunks_data[idx]
        except (ValueError, IndexError, KeyError, TypeError):
            continue
        hits.append((item.get("parent"), _parse_dimension(item.get("child", ""))))

    # BM25 召回
    for idx in get_top_bm25_indices(knowledge_base, search_query, top_k):
        try:
            item = knowledge_base.chunks_data[idx]
        except (IndexError, KeyError):
            continue
        hits.append((item.get("parent"), _parse_dimension(item.get("child", ""))))

    return hits


def retrieve_chunk_records(
    query: str,
    rewritten_query: str,
    resources: AppResources,
    knowledge_base: KnowledgeBase,
    collection,
    top_k: int = RETRIEVAL_TOP_K,
) -> Dict[str, set]:
    """双链路召回并按父块聚合维度命中：{parent_text: {维度集合}}。"""
    hits = _retrieve_hits(query, resources, knowledge_base, collection, top_k)
    hits += _retrieve_hits(rewritten_query, resources, knowledge_base, collection, top_k)
    parent_dims: Dict[str, set] = {}
    for parent, dim in hits:
        if not parent:
            continue
        parent_dims.setdefault(parent, set())
        if dim:
            parent_dims[parent].add(dim)
    return parent_dims


# 意图维度 → 父块中需保留的字段（与 _build_parent_text 字段名对齐）
DIMENSION_PARENT_FIELDS: Dict[str, List[str]] = {
    "疾病描述": ["疾病描述"],
    "典型症状": ["典型症状"],
    "病因": ["病因"],
    "推荐检查": ["推荐检查"],
    "治疗": ["治疗方式", "治疗周期", "治愈概率", "参考费用"],
    "就诊科室": ["就诊科室"],
}


def rerank_parents(
    search_query: str,
    parents: List[str],
    resources: AppResources,
    top_n: int = RERANK_TOP_N,
    score_threshold: float = RERANK_SCORE_THRESHOLD,
) -> List[str]:
    """CrossEncoder 重排，返回打分最高的 top_n 个父块。

    低于 score_threshold 的父块视为检索噪声直接丢弃（不再硬凑 top_n），
    但至少保留 top1，避免库外问题上下文为空。
    """
    if not parents:
        return []
    pairs = [[search_query, parent] for parent in parents]
    scores = resources.rerank_model.predict(pairs)
    ranked = sorted(zip(parents, scores), key=lambda item: item[1], reverse=True)
    kept = [parent for parent, score in ranked if score >= score_threshold][:top_n]
    if not kept:
        kept = [ranked[0][0]]
    return kept


def build_messages(query: str, context: str, history: Optional[List[Dict]]) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": MEDICAL_SYSTEM_PROMPT}]
    if history:
        messages.extend({"role": message["role"], "content": message["content"]} for message in history[-8:])
    messages.append({"role": "user", "content": f"参考内容：\n{context}\n\n当前问题：{query}"})
    return messages


def prepare_context(
    query: str,
    resources: AppResources,
    knowledge_base: KnowledgeBase,
    collection,
    history: Optional[List[Dict]] = None,
    *,
    rewrite: Optional[Tuple[str, str]] = None,
) -> Tuple[str, str, List[str]]:
    """返回 (改写后的检索式, 拼接后的上下文, 最终采用的父块列表)。

    父块列表用于前端做来源溯源：答案中的 `[来源: 疾病名·字段]` 可映射回原始卡片。
    """
    search_query, intent = rewrite if rewrite is not None else rewrite_query(query, history, resources)
    parent_dims = retrieve_chunk_records(query, search_query, resources, knowledge_base, collection)
    all_parents = list(parent_dims.keys())

    if intent in DIMENSION_PARENT_FIELDS and all_parents:
        matched = [p for p in all_parents if intent in parent_dims[p]]
        other = [p for p in all_parents if intent not in parent_dims[p]]
        if matched:
            # 维度命中优先：在命中集合内重排取满 top_n，不足再从其他补充
            final_parents = rerank_parents(search_query, matched, resources, RERANK_TOP_N)
            need = max(0, RERANK_TOP_N - len(final_parents))
            if need:
                final_parents += rerank_parents(search_query, other, resources, need)
        else:
            final_parents = rerank_parents(search_query, all_parents, resources, RERANK_TOP_N)
    else:
        final_parents = rerank_parents(search_query, all_parents, resources, RERANK_TOP_N)

    # 维度感知排序：命中维度的父块优先，但返回完整父块，避免 ground_truth 跨维度事实被裁剪丢失
    final_context_text = PARENT_SEPARATOR.join(final_parents)
    return search_query, final_context_text, final_parents


def rag_pipeline(
    query: str,
    resources: AppResources,
    knowledge_base: KnowledgeBase,
    collection,
    history: Optional[List[Dict]] = None,
    answer_model: str = DEFAULT_ANSWER_MODEL_NAME,
) -> Tuple[str, str]:
    _, final_context_text, _ = prepare_context(query, resources, knowledge_base, collection, history)
    response = resources.client_ai.chat.completions.create(
        model=answer_model,
        messages=build_messages(query, final_context_text, history),
        temperature=0.3,
    )
    return response.choices[0].message.content, final_context_text


def rag_pipeline_stream(
    query: str,
    resources: AppResources,
    knowledge_base: KnowledgeBase,
    collection,
    history: Optional[List[Dict]] = None,
    answer_model: str = DEFAULT_ANSWER_MODEL_NAME,
    *,
    clarify: bool = False,
) -> Tuple[Iterable[Tuple[str, str]], str, List[str]]:
    """流式生成，返回 (事件流, 拼接后的上下文, 最终采用的父块列表)。

    事件流元素为 (kind, text)，kind ∈ {"reasoning", "content"}：
    - "reasoning"：思维链，仅用于前端展示——不进入答案上下文、不进入对话历史；
    - "content"：正式回答内容。

    clarify=True 时，改写模型也判断信息是否足够。需要澄清时只返回追问，等待补充后再检索。
    常规答案生成使用同一 prepare_context、同一 build_messages、
    temperature=0.3 的单次调用。思维链来自一次**相互独立**的额外调用：
    以 enable_thinking=True 请求同一份 messages，只取 reasoning_content，
    模型一旦开始产出正文立即中断并关闭连接（其正文被丢弃）。两次调用互不可见，
    因此思维链不可能条件化答案；思维链调用失败时静默降级为只出答案。
    """
    rewrite = None
    if clarify:
        try:
            rewrite, questions = _plan_chat_query(query, history, resources)
        except Exception:
            return iter([("content", "暂时无法处理这条消息，请稍后重新发送。")]), "", []
        if questions:
            return iter([("content", "\n\n".join(questions))]), "", []
    _, final_context_text, final_parents = prepare_context(
        query, resources, knowledge_base, collection, history, rewrite=rewrite,
    )
    messages = build_messages(query, final_context_text, history)
    if clarify:
        messages[0]["content"] += (
            "\n用户回复追问时，请结合原始诉求和用户明确补充的信息回答。"
            "若关键信息仍不足，说明无法针对个人情况判断，仅提供有资料支持的一般知识。"
            "不要把检索到的疾病当作用户的诊断，也不要提供个人用药方案。"
        )

    def stream_generator():
        # 阶段 1：思维链（独立调用，只展示、不进答案上下文）
        try:
            think_resp = resources.client_ai.chat.completions.create(
                model=answer_model,
                messages=messages,
                stream=True,
                extra_body={"enable_thinking": True},
            )
            try:
                for chunk in think_resp:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    reasoning = getattr(delta, "reasoning_content", None)
                    if reasoning:
                        yield "reasoning", reasoning
                    elif getattr(delta, "content", None):
                        # 思考模式开始产出正文 → 丢弃并立即中断（省时间/token）
                        break
            finally:
                try:
                    think_resp.close()
                except Exception:
                    pass
        except Exception:
            # 思考模式不可用时静默降级：不影响下方答案生成
            pass

        # 阶段 2：正式答案（与原项目完全相同的调用）
        ans_resp = resources.client_ai.chat.completions.create(
            model=answer_model,
            messages=messages,
            temperature=0.3,
            stream=True,
        )
        for chunk in ans_resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield "content", chunk.choices[0].delta.content

    return stream_generator(), final_context_text, final_parents
