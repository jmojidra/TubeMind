from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Indexing (Document Ingestion)
video_id = "Gfr50f6ZBvo"  # only the ID, not full URL
try:
    # Fetch English transcript
    transcript = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    )

    # Flatten transcript into plain text
    transcript_text = " ".join(
        snippet.text for snippet in transcript.snippets
    )

    print(transcript_text)


except TranscriptsDisabled:
    print("No captions available for this video.")

# Text Splitting
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript_text])

print(f"Total chunks: {len(chunks)}")

# Embedding Generation and Storing in Vector Store
embeddings = OllamaEmbeddings(model="mxbai-embed-large:latest")
vector_store = FAISS.from_documents(chunks, embeddings)

# Retrieval
retriever = vector_store.as_retriever(
    search_type="similarity", search_kwargs={"k": 4})

# Augmentation
llm = ChatOllama(model="qwen3:1.7b", temperature=0.2)
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables=['context', 'question']
)

question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs = retriever.invoke(question)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

final_prompt = prompt.invoke({"context": context_text, "question": question})

# Generation
answer = llm.invoke(final_prompt)
print(answer.content)

# Building a Chain


def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

# parallel_chain.invoke('who is Demis')
parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

result = main_chain.invoke('Can you summarize the video')
print("*"*10, "FINAL RESULT \n", "*"*10)
print(result)
