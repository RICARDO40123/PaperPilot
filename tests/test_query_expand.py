"""Tests for RAG query expansion."""

from services.retrieval import expand_query


def test_expand_chinese_loss_query():
    q = "损失函数是什么"
    expanded = expand_query(q)
    assert "loss" in expanded.lower()
    assert "focal" in expanded.lower()


def test_expand_english_query_unchanged():
    q = "What is the loss function?"
    expanded = expand_query(q)
    assert expanded == q
