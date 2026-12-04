"""Verify the dataset actually sent by a running local Streamlit service.

This creates a read-only page session; it does not start a RAG evaluation.
Run separately from unittest after restarting the application.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import time

import pyarrow as pa
import websocket
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ClientState_pb2 import ClientState
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg


def verify(url: str, timeout: int) -> dict:
    from rag_system.services.fixed_benchmark import load_fixed_benchmark

    expected = load_fixed_benchmark()
    tables, success_messages, errors = [], [], []
    connection = websocket.create_connection(
        url.replace("http://", "ws://").rstrip("/")+"/_stcore/stream",
        subprotocols=["streamlit"], origin=url.rstrip("/"), timeout=timeout,
        http_no_proxy=["127.0.0.1", "localhost"],
    )
    try:
        request = BackMsg(rerun_script=ClientState(query_string=""))
        connection.send_binary(request.SerializeToString())
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            message = ForwardMsg()
            payload = connection.recv()
            if not isinstance(payload, bytes):
                continue
            message.ParseFromString(payload)
            if message.WhichOneof("type") == "delta" and message.delta.HasField("new_element"):
                element = message.delta.new_element
                kind = element.WhichOneof("type")
                if kind == "arrow_data_frame":
                    tables.append(pa.ipc.open_stream(element.arrow_data_frame.data).read_all().to_pandas())
                elif kind == "dataframe":
                    tables.append(pa.ipc.open_stream(element.dataframe.arrow_data.data).read_all().to_pandas())
                elif kind == "alert":
                    success_messages.append(element.alert.body)
                elif kind == "exception":
                    errors.append(element.exception.message)
            if message.WhichOneof("type") == "script_finished":
                if message.script_finished == ForwardMsg.FINISHED_EARLY_FOR_RERUN:
                    continue
                break
        else:
            raise TimeoutError("运行中的服务未及时完成页面加载")
    finally:
        connection.close()
    if errors:
        raise AssertionError(f"运行中的页面发生错误：{errors}")
    candidates = [table for table in tables if {"题号", "疾病", "问题", "标准答案", "选题分组"} <= set(table.columns)]
    if len(candidates) != 1:
        raise AssertionError(f"运行中的页面没有唯一题集表格；收到 {len(candidates)} 个")
    table = candidates[0]
    rows = table.to_dict("records")
    if len(rows) != 100 or table["疾病"].nunique() != 100:
        raise AssertionError(f"运行中的页面为 {len(rows)} 题 / {table['疾病'].nunique()} 种疾病，仍存在重复或数量错误")
    group_counts = Counter(table["选题分组"])
    if len(group_counts) != 20 or set(group_counts.values()) != {5}:
        raise AssertionError("运行中的页面选题分组不正确")
    for actual, case in zip(rows, expected["cases"]):
        for column, field in (("题号", "id"), ("疾病", "disease"), ("问题", "query"),
                              ("标准答案", "ground_truth"), ("选题分组", "selection_group")):
            if actual[column] != case[field]:
                raise AssertionError(f"运行中的 {case['id']} 的 {column} 与当前题集不一致")
    if not any(expected["benchmark_id"] in text and "重复疾病 0" in text for text in success_messages):
        raise AssertionError("运行中的页面未显示当前版本和重复数")
    return {"url": url, "benchmark_id": expected["benchmark_id"], "version": expected["version"],
            "questions": len(rows), "unique_diseases": table["疾病"].nunique(), "duplicates": 0,
            "groups": len(group_counts), "all_questions_and_answers_match": True,
            "first_question": rows[0]["问题"], "last_question": rows[-1]["问题"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    print(json.dumps(verify(args.url, args.timeout), ensure_ascii=False, indent=2))
