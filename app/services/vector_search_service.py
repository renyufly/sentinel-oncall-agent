"""向量检索服务模块"""

from typing import Any, Dict, List

from loguru import logger
from pymilvus import Collection

from app.core.milvus_client import milvus_manager
from app.services.vector_embedding_service import vector_embedding_service

# 之前已将文档向量化存储到了 Milvus，召回时也从这个数据库去查询。
# 流程分两步：
# 1.将查询文本向量化
# 2.相似度查询

class SearchResult:
    """搜索结果类"""

    def __init__(
        self,
        id: str,
        content: str,
        score: float,
        metadata: Dict[str, Any],
    ):
        self.id = id
        self.content = content
        self.score = score   # L2 欧氏距离, 越小越相似
        self.metadata = metadata

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


class VectorSearchService:
    """向量检索服务 - 负责从 Milvus 中搜索相似向量"""

    def __init__(self):
        """初始化向量检索服务"""
        logger.info("向量检索服务初始化完成")

    def search_similar_documents(self, query: str, top_k: int = 3) -> List[SearchResult]:
        """
        搜索相似文档

        Args:
            query: 查询文本
            top_k: 返回最相似的K个结果

        Returns:
            List[SearchResult]: 搜索结果列表

        Raises:
            RuntimeError: 搜索失败时抛出
        """
        try:
            logger.info(f"开始搜索相似文档, 查询: {query}, topK: {top_k}")

            # 1. 将查询文本向量化
            query_vector = vector_embedding_service.embed_query(query)
            logger.debug(f"查询向量生成成功, 维度: {len(query_vector)}")

            # 2. 获取 collection
            collection: Collection = milvus_manager.get_collection()

            # 3. 构建搜索参数
            search_params = {
                "metric_type": "L2",  # 欧氏距离，与创建索引时的距离度量保持一致
                "params": {"nprobe": 10}, # 搜索时探测的cluster 数量，越大越精确但越慢
            }

            # 4. 执行搜索
            results = collection.search(
                data=[query_vector],  # 查询向量(批量,这里传入的只有一条)
                anns_field="vector",  # 向量字段名,与入库时一致
                param=search_params,
                limit=top_k,          # 返回最相似的前 K 条
                output_fields=["id", "content", "metadata"], # 需要返回的字段
            )

            # 5. 解析搜索结果
            '''
            一次搜索可能包含多个查询，每个查询又返回多条命中结果
            调用一次 collection.search()可以同时传入多个查询向量。例如，同时查两个问题。
            '''
            search_results = []
            for hits in results:
                # 取出一个查询的结果列表
                for hit in hits:
                    # 取出其中的一条命中结果
                    result = SearchResult(
                        id=hit.entity.get("id"),
                        content=hit.entity.get("content"),
                        score=hit.distance,  # L2 距离，越小越相似
                        metadata=hit.entity.get("metadata", {}),
                    )
                    search_results.append(result)

            logger.info(f"搜索完成, 找到 {len(search_results)} 个相似文档")
            return search_results

        except Exception as e:
            logger.error(f"搜索相似文档失败: {e}")
            raise RuntimeError(f"搜索失败: {e}") from e


# 全局单例
vector_search_service = VectorSearchService()
