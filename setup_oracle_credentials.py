"""
Oracle Credentials Setup Script
==============================

This script helps set up Oracle Database credentials for the LangChain agent.
It creates the necessary credentials in the Oracle Database for third-party
providers like Oracle GenAI and HuggingFace.

Usage:
    python setup_oracle_credentials.py
"""

import oracledb
import yaml
import os
import json
from typing import Dict, Any


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}


def setup_oracle_connection(config: Dict[str, Any]) -> oracledb.Connection:
    """Setup Oracle Database connection."""
    try:
        # Configure wallet if available
        wallet_location = config.get('ORACLE_DB_WALLET_LOCATION')
        if wallet_location and os.path.exists(wallet_location):
            oracledb.init_oracle_client(config_dir=wallet_location)
        
        # Connect to database
        connection = oracledb.connect(
            user=config.get('ORACLE_DB_USERNAME', 'ADMIN'),
            password=config.get('ORACLE_DB_PASSWORD'),
            dsn=config.get('ORACLE_DB_DSN', 'rag_high')
        )
        print("✅ Oracle Database connection established")
        return connection
        
    except Exception as e:
        print(f"❌ Failed to connect to Oracle Database: {e}")
        raise


def create_oci_credential(connection: oracledb.Connection, config: Dict[str, Any]):
    """Create Oracle Cloud Infrastructure credential."""
    try:
        # Get OCI config file path
        oci_config_path = os.path.expanduser("~/.oci/config")
        
        if not os.path.exists(oci_config_path):
            print("❌ OCI config file not found at ~/.oci/config")
            print("Please run 'oci setup config' to create it first")
            return False
        
        # Read OCI config
        import configparser
        oci_config = configparser.ConfigParser()
        oci_config.read(oci_config_path)
        
        profile = config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
        if profile not in oci_config:
            print(f"❌ Profile '{profile}' not found in OCI config")
            return False
        
        # Read private key
        key_file = oci_config[profile].get('key_file')
        if key_file:
            key_file = os.path.expanduser(key_file)
            if os.path.exists(key_file):
                with open(key_file, 'r') as f:
                    private_key = f.read()
            else:
                print(f"❌ Private key file not found: {key_file}")
                return False
        else:
            print("❌ No key_file specified in OCI config")
            return False
        
        # Create credential JSON
        credential_data = {
            "user_ocid": oci_config[profile].get('user'),
            "tenancy_ocid": oci_config[profile].get('tenancy'),
            "compartment_ocid": config.get('OCI_COMPARTMENT_ID'),
            "private_key": private_key,
            "fingerprint": oci_config[profile].get('fingerprint')
        }
        
        # Execute SQL to create credential
        with connection.cursor() as cursor:
            cursor.execute("""
                begin
                    -- Drop existing credential if it exists
                    begin
                        dbms_vector_chain.drop_credential(credential_name => 'OCI_CRED');
                    exception
                        when others then null;
                    end;
                    
                    -- Create new credential
                    dbms_vector_chain.create_credential(
                        credential_name => 'OCI_CRED',
                        params => :1
                    );
                end;
            """, [json.dumps(credential_data)])
            
        connection.commit()
        print("✅ OCI credential created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create OCI credential: {e}")
        return False


def create_huggingface_credential(connection: oracledb.Connection, config: Dict[str, Any]):
    """Create HuggingFace credential."""
    try:
        hf_token = config.get('HUGGING_FACE_HUB_TOKEN')
        if not hf_token:
            print("❌ HUGGING_FACE_HUB_TOKEN not found in config")
            return False
        
        # Create credential JSON
        credential_data = {
            "access_token": hf_token
        }
        
        # Execute SQL to create credential
        with connection.cursor() as cursor:
            cursor.execute("""
                begin
                    -- Drop existing credential if it exists
                    begin
                        dbms_vector_chain.drop_credential(credential_name => 'HF_CRED');
                    exception
                        when others then null;
                    end;
                    
                    -- Create new credential
                    dbms_vector_chain.create_credential(
                        credential_name => 'HF_CRED',
                        params => :1
                    );
                end;
            """, [json.dumps(credential_data)])
            
        connection.commit()
        print("✅ HuggingFace credential created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create HuggingFace credential: {e}")
        return False


def load_onnx_model(connection: oracledb.Connection, 
                   onnx_dir: str = "DEMO_PY_DIR", 
                   onnx_file: str = "tinybert.onnx", 
                   model_name: str = "demo_model"):
    """Load ONNX model into Oracle Database."""
    try:
        from langchain_oracledb.embeddings.oracleai import OracleEmbeddings
        
        OracleEmbeddings.load_onnx_model(connection, onnx_dir, onnx_file, model_name)
        print(f"✅ ONNX model '{model_name}' loaded successfully")
        return True
        
    except ImportError:
        print("❌ langchain-oracledb not available for ONNX model loading")
        return False
    except Exception as e:
        print(f"❌ Failed to load ONNX model: {e}")
        return False


def create_demo_table(connection: oracledb.Connection):
    """Create demo table with sample data."""
    try:
        with connection.cursor() as cursor:
            # Drop table if exists
            cursor.execute("drop table if exists demo_tab")
            
            # Create table
            cursor.execute("create table demo_tab (id number, data clob)")
            
            # Insert sample data
            sample_data = [
                (1, "Oracle Database 23ai introduces revolutionary AI capabilities including vector search, which enables semantic similarity searches across unstructured data. This powerful feature allows developers to build advanced RAG applications with enterprise-grade performance and security."),
                (2, "The Oracle AI Vector Search functionality seamlessly integrates with existing relational data, providing a unified platform for both structured and unstructured data processing. This eliminates the need for separate vector databases and reduces data fragmentation."),
                (3, "LangChain integration with Oracle Database 23ai provides a comprehensive framework for building sophisticated AI applications. The combination offers document loading, text splitting, embedding generation, and vector storage capabilities all within the Oracle ecosystem.")
            ]
            
            cursor.executemany("insert into demo_tab values (:1, :2)", sample_data)
            
        connection.commit()
        print("✅ Demo table created with sample data")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create demo table: {e}")
        return False


def setup_directory_for_onnx(connection: oracledb.Connection):
    """Setup directory for ONNX model files."""
    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                begin
                    -- Create directory for ONNX files
                    execute immediate 'create or replace directory DEMO_PY_DIR as ''/tmp/oracle_models''';
                    execute immediate 'grant read, write on directory DEMO_PY_DIR to public';
                end;
            """)
            
        connection.commit()
        print("✅ DEMO_PY_DIR directory created")
        print("📁 Place your ONNX model files in /tmp/oracle_models/ on the database server")
        return True
        
    except Exception as e:
        print(f"❌ Failed to setup directory: {e}")
        return False


def main():
    """Main setup function."""
    print("🔧 Oracle Credentials Setup for LangChain Agent")
    print("=" * 50)
    
    # Load configuration
    config = load_config()
    if not config:
        print("❌ Failed to load configuration")
        return
    
    # Setup database connection
    try:
        connection = setup_oracle_connection(config)
    except Exception:
        return
    
    print("\n📋 Setup Options:")
    print("1. Create OCI credential")
    print("2. Create HuggingFace credential")
    print("3. Create demo table")
    print("4. Setup ONNX directory")
    print("5. Load ONNX model")
    print("6. Setup all")
    
    choice = input("\nEnter your choice (1-6): ").strip()
    
    try:
        if choice == "1":
            create_oci_credential(connection, config)
        elif choice == "2":
            create_huggingface_credential(connection, config)
        elif choice == "3":
            create_demo_table(connection)
        elif choice == "4":
            setup_directory_for_onnx(connection)
        elif choice == "5":
            onnx_file = input("Enter ONNX file name (default: tinybert.onnx): ").strip() or "tinybert.onnx"
            model_name = input("Enter model name (default: demo_model): ").strip() or "demo_model"
            load_onnx_model(connection, "DEMO_PY_DIR", onnx_file, model_name)
        elif choice == "6":
            print("\n🚀 Setting up all components...")
            create_oci_credential(connection, config)
            create_huggingface_credential(connection, config)
            create_demo_table(connection)
            setup_directory_for_onnx(connection)
        else:
            print("❌ Invalid choice")
    
    except Exception as e:
        print(f"❌ Setup failed: {e}")
    
    finally:
        connection.close()
        print("\n✅ Setup complete!")


if __name__ == "__main__":
    main()
