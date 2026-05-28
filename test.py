
from rag_kb.config import load_config
from rag_kb.embeddings_setup import build_embeddings
config = load_config()

print('='*50)
print('✅ 程序真实加载的配置：')
print(f'接口地址(BASE_URL): {config.openai_api_base}')
print(f'嵌入模型: {config.embedding_model}')
print(f'API_KEY(掩码): {config.openai_api_key[:5]}...{config.openai_api_key[-5:]}')
print('='*50)

# 判断是否访问DeepSeek
if 'deepseek' in str(config.openai_api_base).lower():
    print('🟢 正确：程序正在访问 DeepSeek！')
else:
    print('🔴 错误：程序正在访问 OpenAI 官方！')


emb = build_embeddings(config)

print("接口地址:", emb.openai_api_base)
print("模型:", emb.model)