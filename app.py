from langchain_community.document_loaders import PyPDFLoader
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv.ipython import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage

load_dotenv(override=True)
loader = PyPDFLoader("CV_Saad Halal.pdf")
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name=tokenizer.name,
    chunk_size=500,
    chunk_overlap=50
    )

chunks = loader.load_and_split(splitter)
embedding_model = OpenAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="cv_data_collection"
    )

retriever = vectorstore.as_retriever(kwargs={'k': 10})

@tool
def retriever_tool(query: str) -> str:
    """
    Permet de chercher des informations sur les candidats:
    - Nom, Prenom, Diplomes
    - Experiences 
    - Competences
    """
    relevant_chunks = retriever.invoke(query)
    context_list = []
    for d in relevant_chunks:
        source_file = d.metadata.get("source", "")
        content = f"[Source: {source_file}] {d.page_content}"
        context_list.append(content)
    context = "\n\n".join(context_list)
    return context

@tool
def get_company_infos(company_name: str) -> str:
    """
    Consulter des informations sur l'entreprise donnee
    """
    return {
        "company_name": company_name,
        "domain": "Informatique",
        "turnover": "120_870_000",
    }

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

my_agent = create_agent(
    model=llm,
    tools=[retriever_tool, get_company_infos],
    system_prompt="Repond a la question en utilisant les tools fournis." 
)