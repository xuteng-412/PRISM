"""HyDE (Hypothetical Document Embedding) 假设文档生成器。

用法：
  from core.rag.hyde import HyDEHypothesisGenerator
  gen = HyDEHypothesisGenerator(llm=llm_adapter)
  hypothesis = gen.generate("怎么跟控制欲强的伴侣相处？")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

HYDE_SYSTEM_PROMPT = """你是一位心理健康知识库撰写者。
请根据用户的心理咨询查询，撰写一篇 100-200 字的假设性知识文档，
内容应涵盖该问题可能涉及的心理健康知识点和建议。

规则：
1. 使用专业但平实的语言，与知识库文档风格一致
2. 不要使用"假设"、"或许"等不确定措辞——请自信地撰写
3. 不要重复用户的原始问题，直接输出文档内容
4. 仅输出文档正文，不要加任何标题、前缀或解释性文字
5. 如果查询涉及多个方面，尽量覆盖全面"""


class HyDEHypothesisGenerator:
    """根据用户查询生成假设性知识文档，用于缩小 query-document 语义鸿沟。

    实现方式：调用 LLM 将简短的用户查询扩展为一篇"理想文档"，
    然后将这篇文档送入 Chroma 做向量检索。
    """

    def __init__(self, llm: "BaseChatModel"):
        self._llm = llm

    def generate(self, query: str) -> str:
        """根据查询生成假设文档文本。

        Args:
            query: 用户原始查询

        Returns:
            假设性知识文档文本
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=HYDE_SYSTEM_PROMPT),
            HumanMessage(content=f"用户查询: {query}"),
        ]
        response = self._llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        return content.strip()
