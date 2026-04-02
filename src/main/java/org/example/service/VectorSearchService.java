package org.example.service;

import io.milvus.client.MilvusServiceClient;
import io.milvus.grpc.SearchResults;
import io.milvus.param.R;
import io.milvus.param.dml.SearchParam;
import io.milvus.response.SearchResultsWrapper;
import lombok.Getter;
import lombok.Setter;
import org.example.constant.MilvusConstants;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * 向量搜索服务
 * 负责从 Milvus 中搜索相似向量
 */
@Service
public class VectorSearchService {

    private static final Logger logger = LoggerFactory.getLogger(VectorSearchService.class);

    @Autowired
    private MilvusServiceClient milvusClient;

    @Autowired
    private VectorEmbeddingService embeddingService;

    /**
     * 搜索相似文档
     * 
     * @param query 查询文本
     * @param topK 返回最相似的K个结果
     * @return 搜索结果列表
     */
    public List<SearchResult> searchSimilarDocuments(String query, int topK) {
        try {
            logger.info("开始搜索相似文档, 查询: {}, topK: {}", query, topK);

            // 1. 将查询文本向量化
            List<Float> queryVector = embeddingService.generateQueryVector(query);
            logger.debug("查询向量生成成功, 维度: {}", queryVector.size());//豆包的模型维度：1024维

            // 2. 构建搜索参数
            SearchParam searchParam = SearchParam.newBuilder()
                    // 指定要搜索的集合（Table）名称
                    .withCollectionName(MilvusConstants.MILVUS_COLLECTION_NAME)
                    // 指定向量字段名称（与 collection 定义时一致）
                    .withVectorFieldName("vector")
                    // 指定要搜索的向量列表（这里是单个查询向量）
                    .withVectors(Collections.singletonList(queryVector))
                    // 指定返回最相似的K个结果
                    .withTopK(topK)
                    // 指定距离度量类型（欧氏距离：L2距离）计算相似度。值越小表示越相似
                    .withMetricType(io.milvus.param.MetricType.L2)
                    // 指定除了向量外，还需要数据库顺便把 id, content, metadata 这几个字段也查出来返回
                    .withOutFields(List.of("id", "content", "metadata"))
                    // 可选：指定搜索参数，如 nprobe（搜索时访问的簇数量），值越大搜索越精确但速度越慢
                    .withParams("{\"nprobe\":10}")
                    .build();

            // 3. 执行搜索
            R<SearchResults> searchResponse = milvusClient.search(searchParam);

            if (searchResponse.getStatus() != 0) {
                throw new RuntimeException("向量搜索失败: " + searchResponse.getMessage());
            }

            // 4. // 使用包装器解析搜索结果
            SearchResultsWrapper wrapper = new SearchResultsWrapper(searchResponse.getData().getResults());
            List<SearchResult> results = new ArrayList<>();

            // getRowRecords(0) 代表第一条查询语句的结果（因为我们只传了一个 queryVector）
            for (int i = 0; i < wrapper.getRowRecords(0).size(); i++) {
                SearchResult result = new SearchResult();
                // 提取 ID：通过 getIDScore 获取第 i 个结果的 ID
                result.setId((String) wrapper.getIDScore(0).get(i).get("id"));
                // 提取正文：通过 getFieldData 获取之前 withOutFields 指定的 content 字段
                result.setContent((String) wrapper.getFieldData("content", 0).get(i));
                // 提取分数：L2 距离分值，分数越低代表相似度越高
                result.setScore(wrapper.getIDScore(0).get(i).getScore());
                
                // 解析 metadata
                Object metadataObj = wrapper.getFieldData("metadata", 0).get(i);
                if (metadataObj != null) {
                    result.setMetadata(metadataObj.toString());
                }
                
                results.add(result);
            }

            logger.info("搜索完成, 找到 {} 个相似文档", results.size());
            return results;

        } catch (Exception e) {
            logger.error("搜索相似文档失败", e);
            throw new RuntimeException("搜索失败: " + e.getMessage(), e);
        }
    }

    /**
     * 搜索结果类
     */
    @Setter
    @Getter
    public static class SearchResult {
        private String id;
        private String content;
        private float score;
        private String metadata;

    }
}
