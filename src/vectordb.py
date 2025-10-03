import os
import chromadb
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter



class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load embedding model
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )

        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(self, text: str, chunk_size: int = 500, file_name="None" ) -> List[str]:
        """
        Simple text chunking by splitting on spaces and grouping into chunks.

        Args:
            text: Input text to chunk
            chunk_size: Approximate number of characters per chunk

        Returns:
            List of text chunks
        """
        # TODO: Implement text chunking logic
        # You have several options for chunking text - choose one or experiment with multiple:
        #
        # OPTION 1: Simple word-based splitting
        #   - Split text by spaces and group words into chunks of ~chunk_size characters
        #   - Keep track of current chunk length and start new chunks when needed
        #
        # OPTION 2: Use LangChain's RecursiveCharacterTextSplitter
        #   - from langchain_text_splitters import RecursiveCharacterTextSplitter
        #   - Automatically handles sentence boundaries and preserves context better
        #
        # OPTION 3: Semantic splitting (advanced)
        #   - Split by sentences using nltk or spacy
        #   - Group semantically related sentences together
        #   - Consider paragraph boundaries and document structure
        #
        # Feel free to try different approaches and see what works best!

        print(f"Chunking text into pieces of ~{chunk_size} characters...")
        chunks = []
        # Your implementation here
        chunk_overlap=int(chunk_size/10)
        print(f"Using chunk overlap of {chunk_overlap} characters.")

        text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,          # ~500 words per chunk
        chunk_overlap=chunk_overlap,        # Overlap to preserve context
        separators=["\n\n", "\n", ". ", " ", ""]
        )
        print(f"Using RecursiveCharacterTextSplitter with chunk size {chunk_size} and overlap {chunk_overlap}.")

        print("Splitting text...")
        chunks = text_splitter.split_text(text)
        # Add metadata to each chunk
        print(f"Created {len(chunks)} chunks while splitting text.")

        chunk_results = []
        for i, chunk in enumerate(chunks):
            print(f"Chunk {i}: {chunk[:20]}... (length: {len(chunk)})")
            chunk_results.append({
                "content": chunk,
                "chunk_id": f"chunk_{i}",
                "file_name": file_name,
            })
        print(f"Created {len(chunks)} chunks and returning it.")

        return chunk_results

    def add_documents(self, documents: List) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents
        """
        # TODO: Implement document ingestion logic
        # HINT: Loop through each document in the documents list
        # HINT: Extract 'content' and 'metadata' from each document dict
        # HINT: Use self.chunk_text() to split each document into chunks
        # HINT: Create unique IDs for each chunk (e.g., "doc_0_chunk_0")
        # HINT: Use self.embedding_model.encode() to create embeddings for all chunks
        # HINT: Store the embeddings, documents, metadata, and IDs in your vector database
        # HINT: Print progress messages to inform the user

        print(f"Processing {len(documents)} documents...")

        all_chunktexts = []
        all_chunkmetadatas = []
        all_chunkids = []

        doc_counter = 0
        for doc_idx, doc_entry in enumerate(documents):
            # Support different document formats: (doc_obj, filename) or plain string
            source = "unknown"
            if isinstance(doc_entry, tuple) and len(doc_entry) >= 2:
                doc_obj, source = doc_entry[0], doc_entry[1]
                print(f"IS TUPLE - Processing document {doc_idx} from file: {source}")
            else:
                print(f"NOT TUPLE - Processing document {doc_idx} with no associated file")
                doc_obj = doc_entry

            # Extract text content
            if hasattr(doc_obj, "page_content"):
                text = doc_obj.page_content
                print(f"Extracted text from page_content, length: {len(text)}")
            else:
                text = str(doc_obj)
                print(f"Converted doc_obj to string, length: {len(text)}")

            # Chunk the document
            chunks = self.chunk_text(text, file_name=source)
            print(f"Document {doc_idx} chunked into {len(chunks)} chunks.")

            # Prepare ids, documents, and metadatas for this document's chunks
            for c_idx, chunk in enumerate(chunks):
                chunk_id = f"doc{doc_idx}_chunk{c_idx}"
                all_chunkids.append(chunk_id)
                all_chunktexts.append(chunk["content"])
                all_chunkmetadatas.append({"source": source, "chunk_id": chunk["chunk_id"]})
                print("added chunk:", chunk_id)

            doc_counter += 1

        if not all_chunktexts:
            print("No text chunks to add.")
            return

        # Compute embeddings for all chunks
        print(f"Encoding {len(all_chunktexts)} chunks with model: {self.embedding_model_name}")
        embeddings = self.embedding_model.encode(all_chunktexts, show_progress_bar=False)

        # Ensure embeddings are a list of lists
        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()
            print("Converted embeddings from np.ndarray to list.")
        elif not isinstance(embeddings, list):
            embeddings = list(embeddings)
            print("Converted embeddings to list.")

        # Add to ChromaDB collection
        print("Adding chunks to ChromaDB collection...")
        self.collection.add(
            ids=all_chunkids,
            documents=all_chunktexts,
            metadatas=all_chunkmetadatas,
            embeddings=embeddings,
        )

        print("Documents added to vector database")

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.

        Args:
            query: Search query
            n_results: Number of results to return

        Returns:
            Dictionary containing search results with keys: 'documents', 'metadatas', 'distances', 'ids'
        """
        # TODO: Implement similarity search logic
        # HINT: Use self.embedding_model.encode([query]) to create query embedding
        # HINT: Convert the embedding to appropriate format for your vector database
        # HINT: Use your vector database's search/query method with the query embedding and n_results
        # HINT: Return a dictionary with keys: 'documents', 'metadatas', 'distances', 'ids'
        # HINT: Handle the case where results might be empty


        print(f"Searching for top {n_results} results for query: {query}")
        # Encode the query
        query_embedding = self.embedding_model.encode([query])
        print("Query embedding generated.")

        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()[0]
        else:
            query_embedding = query_embedding[0]
        print("Query embedding converted to list.")
        print(f"Query embedding length: {len(query_embedding)}")
        print(f"Query embedding full: ", query_embedding)

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            #include=["documents", "metadatas", "distances", "ids"],
        )
        print("Search query executed.")

        # Chroma returns lists per query; take the first query's results
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]
        print(f"Retrieved {len(docs)} results from vector database.")

        assembled_results = []
        for i in range(len(docs)):
            assembled_results.append({
                "id": ids[i] if i < len(ids) else None,
                "document": docs[i],
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": distances[i] if i < len(distances) else None,
            })

        return assembled_results
