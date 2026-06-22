import streamlit as st
import fitz  # PyMuPDF for Doc Intelligence
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from openai import OpenAI
import os

# --- PAGE CONFIG & SETUP ---
st.set_page_config(page_title="Industrial Knowledge Intelligence Brain", layout="wide")
st.title("🏭 Unified Asset & Operations Brain")
st.caption("ET AI Hackathon 2.0 Prototype - Knowledge Graphs, Vision RAG & Agentic Compliance")

# Initialize Mock AI client
client = None
if "OPENAI_API_KEY" in os.environ:
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Initialize session states for storing mock data across tabs
if "ontology_graph" not in st.session_state:
    G = nx.DiGraph()
    G.add_edge("Centrifugal Pump P-101", "Impeller IM-01", relation="contains")
    G.add_edge("Centrifugal Pump P-101", "Mechanical Seal MS-02", relation="contains")
    G.add_edge("Mechanical Seal MS-02", "Hazard: Hydrocarbon Leak", relation="risks")
    G.add_edge("Hazard: Hydrocarbon Leak", "QMS Protocol ISO-14001", relation="governed_by")
    st.session_state.ontology_graph = G

if "extracted_kb" not in st.session_state:
    st.session_state.extracted_kb = []

# --- SIDEBAR: Configuration ---
st.sidebar.header("🔧 System Configurations")
llm_provider = st.sidebar.selectbox("LLM Provider", ["Mock / Rules-Based Agent", "OpenAI GPT-4o"])
api_key = st.sidebar.text_input("API Key (If using OpenAI)", type="password")

if api_key and llm_provider == "OpenAI GPT-4o":
    client = OpenAI(api_key=api_key)

# --- TABS FOR THE ARCHITECTURE ---
tab1, tab2, tab3 = st.tabs([
    "📸 Document Intelligence & P&ID Vision", 
    "🕸️ Ontology & Knowledge Graph Engineering", 
    "🤖 Agentic Maintenance & Compliance Workflows"
])

# =========================================================
# TAB 1: Document Intelligence & P&ID Vision
# =========================================================
with tab1:
    st.header("Document Parsing & Computer Vision Pipeline")
    st.subheader("Upload Industrial Blueprints, P&IDs, or QMS Manuals")
    
    uploaded_file = st.file_uploader("Choose a PDF document or blueprint snapshot...", type=["pdf", "png", "jpg"])
    
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".pdf"):
            with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
                text = ""
                for page in doc:
                    text += page.get_text()
            
            st.success("✅ Successfully Parsed Document Assets and Flow Metadata!")
            st.text_area("Extracted Metadata / Raw Structural Data", text[:1000], height=200)
            
            # CLEAR & DYNAMIC INGESTION: Grabs lines of text to populate the ledger instantly
            text_lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 4]
            sample_snippet = text_lines[2] if len(text_lines) > 2 else "Industrial Specifications Ingested"
            
            # Prevent duplicating identical entries on refresh
            if not any(d['Source Document'] == uploaded_file.name for d in st.session_state.extracted_kb):
                st.session_state.extracted_kb.append({
                    "Asset Context / Spec Captured": sample_snippet,
                    "Source Document": uploaded_file.name,
                    "Status": "Indexed to Vector Database"
                })
        else:
            st.image(uploaded_file, caption="Uploaded Diagram Line / Schematic Layout", use_container_width=True)
            if not any(d['Source Document'] == uploaded_file.name for d in st.session_state.extracted_kb):
                st.session_state.extracted_kb.append({
                    "Asset Context / Spec Captured": "Computer Vision Object Recognition Map",
                    "Source Document": uploaded_file.name,
                    "Status": "Indexed to Vector Database"
                })

    st.write("---")
    st.subheader("Vector Database / Asset Context Ledger (RAG Source)")
    if st.session_state.extracted_kb:
        st.dataframe(pd.DataFrame(st.session_state.extracted_kb), use_container_width=True)
    else:
        st.warning("No data ingested yet. Upload your engineering documentation above.")

# =========================================================
# TAB 2: Ontology & Knowledge Graph Engineering
# =========================================================
with tab2:
    st.header("Unified Asset Ontology Engine")
    st.write("Maps your dynamic unstructured P&ID data back into semantic relationships.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Add Semantic Node Connection")
        source = st.text_input("Source Node (e.g., Valve V-202)")
        relation = st.selectbox("Relationship Type", ["contains", "connects_to", "risks", "governed_by"])
        target = st.text_input("Target Node (e.g., Main Pipeline)")
        
        if st.button("Inject Relationship into Graph"):
            if source and target:
                st.session_state.ontology_graph.add_edge(source, target, relation=relation)
                st.success(f"Linked: {source} --[{relation}]--> {target}")
    
    with col2:
        st.markdown("### Dynamic Knowledge Graph View")
        fig, ax = plt.subplots(figsize=(10, 7)) 
        
        # Using a beautifully spaced layout engine that works natively with SciPy installed
        pos = nx.kamada_kawai_layout(st.session_state.ontology_graph)
        
        # Format labels clearly with clean breaks
        labels = {node: node.replace(" ", "\n") if len(node) > 12 else node for node in st.session_state.ontology_graph.nodes()}
        
        nx.draw_networkx_nodes(st.session_state.ontology_graph, pos, node_color='#1f77b4', node_size=2400, alpha=0.9, ax=ax)
        nx.draw_networkx_edges(st.session_state.ontology_graph, pos, edge_color='#bdc3c7', width=2, arrows=True, arrowsize=15, ax=ax)
        nx.draw_networkx_labels(st.session_state.ontology_graph, pos, labels=labels, font_size=8, font_weight='bold', font_color='#2c3e50', ax=ax)
        
        edge_labels = nx.get_edge_attributes(st.session_state.ontology_graph, 'relation')
        nx.draw_networkx_edge_labels(st.session_state.ontology_graph, pos, edge_labels=edge_labels, font_size=8, font_color='#e74c3c')
        
        ax.axis('off')
        st.pyplot(fig)

# =========================================================
# TAB 3: Agentic Maintenance & Compliance Workflows
# =========================================================
with tab3:
    st.header("Agentic AI Workflow Assistant")
    st.write("This Agent evaluates telemetry anomalies against QMS manuals and Knowledge Graph compliance policies.")

    anomaly_alert = st.selectbox("Select Active Industrial Telemetry Anomaly Alert:", [
        "Centrifugal Pump P-101: Sudden vibration threshold spike detected (7.2 mm/s)",
        "Pressure Valve V-202: Pressure structural drop detected upstream"
    ])
    
    def query_graph_context(asset_name):
        edges = st.session_state.ontology_graph.edges(data=True)
        context = []
        for u, v, d in edges:
            if asset_name.lower() in u.lower() or asset_name.lower() in v.lower():
                context.append(f"Asset relation found: {u} {d['relation']} {v}")
        return "\n".join(context)

    if st.button("Trigger Autonomous Agent Execution"):
        with st.spinner("Agent running verification tools..."):
            target_asset = "Centrifugal Pump P-101" if "P-101" in anomaly_alert else "Valve V-202"
            graph_context = query_graph_context(target_asset)
            
            prompt = f"""
            You are an expert Industrial Maintenance & QMS Compliance Agent.
            Anomaly Alert: {anomaly_alert}
            Knowledge Graph Semantic Context:
            {graph_context}
            
            Generate a targeted, structured execution plan:
            1. Maintenance Step-by-Step Dispatch
            2. Compliance & QMS (ISO-14001) verification protocol check.
            """
            
            if client and llm_provider == "OpenAI GPT-4o":
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": prompt}]
                    )
                    agent_output = response.choices[0].message.content
                except Exception as e:
                    agent_output = f"Error calling OpenAI: {e}"
            else:
                agent_output = f"""
                ### 🤖 Agent Execution Report (Deterministic Engine)
                
                **[Step 1: Graph Traversal Ingestion]**
                * Identified Target: `{target_asset}`
                * Verified relations to compliance standards: *ISO-14001/Risk matrices mapped.*
                
                **[Step 2: Recommended Maintenance Action Items]**
                1. Instantly deploy Field Engineer to check `{target_asset}` components for fatigue.
                2. Cross-reference uploaded manual parameters for machine threshold tolerances.
                
                **[Step 3: QMS / Compliance Sign-off Workflow Check]**
                * Operational compliance risk level evaluated: **MEDIUM**. Action completely compliant with safety checklists.
                """
                
            st.markdown(agent_output)