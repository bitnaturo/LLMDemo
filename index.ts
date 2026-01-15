import "dotenv/config";
import { DirectoryLoader } from "@langchain/classic/document_loaders/fs/directory";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

import { OpenAIEmbeddings, ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { createStuffDocumentsChain } from "@langchain/classic/chains/combine_documents";
import { createRetrievalChain } from "@langchain/classic/chains/retrieval";

async function main() {
  const baseURL = process.env.OPENAI_BASE_URL!;
  const apiKey = process.env.OPENAI_API_KEY!;
  const chatModel = process.env.OPENAI_MODEL!;
  const embModel = process.env.OPENAI_EMBEDDING_MODEL!;

  // 1) 加载本地 docs 目录
  const loader = new DirectoryLoader("./docs", {
    ".txt": (path) => new TextLoader(path),
    ".md": (path) => new TextLoader(path),
  });
  const docs = await loader.load();

  // 2) 切分（推荐用 RecursiveCharacterTextSplitter）
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 800,
    chunkOverlap: 120,
  });
  const splits = await splitter.splitDocuments(docs);

  // 3) Embedding + 向量库
  const embeddings = new OpenAIEmbeddings({
    apiKey,
    model: embModel,
    configuration: { baseURL },
  });

  const vectorStore = await MemoryVectorStore.fromDocuments(splits, embeddings);
  const retriever = vectorStore.asRetriever(4);

  // 4) LLM
  const llm = new ChatOpenAI({
    model: chatModel,
    temperature: 0,
    apiKey,
    configuration: { baseURL },
  });

  // 5) 组合：检索到的 context + 用户问题 input -> 让模型回答
  const prompt = ChatPromptTemplate.fromTemplate(
    `你是一个严谨的助手。只根据给定的资料回答，如果资料不足就说“不确定”。\n\n` +
      `资料：\n{context}\n\n` +
      `问题：{input}\n\n` +
      `回答：`
  );

  const combineDocsChain = await createStuffDocumentsChain({
    llm,
    prompt,
  });

  const ragChain = await createRetrievalChain({
    retriever,
    combineDocsChain,
  });

  // 6) 测试提问
  const result = await ragChain.invoke({
    input: "播放/录制更新是怎么做的？",
  });

  console.log("Answer:\n", result.answer);
}

main().catch((e) => {
  console.error("FAILED:", e);
});
