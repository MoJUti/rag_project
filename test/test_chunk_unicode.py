"""保证切块时中文和表情的 UTF-8 字节不会在边界损坏。"""

import unittest
from unittest.mock import patch

from ingestion.chunking import TokenCounter


class ByteEncoder:
    """模拟一个字符拆成多个 Token 的情形，不依赖本机分词器词表缓存。"""

    @staticmethod
    def encode_ordinary(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids: list[int], errors: str = "replace") -> str:
        return bytes(ids).decode("utf-8", errors)


class UnicodeChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        with patch("tiktoken.get_encoding", return_value=ByteEncoder()):
            self.counter = TokenCounter()

    def test_multibyte_edges_and_special_token_text(self) -> None:
        text = "问答📚中文资料与 <|endoftext|> 示例" * 50
        parts = self.counter.split(text, 17)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(0 < self.counter.count(part) <= 17 for part in parts))

    def test_unrepresentable_character_fails_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "完整字符"):
            self.counter.split("📚", 2)
