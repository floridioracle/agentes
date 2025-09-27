#!/usr/bin/env python3
"""
Oracle DB Connection Diagnostic Tool
Helps identify and resolve common Oracle Autonomous Database connection issues
"""

import yaml
import oracledb
import os
from pathlib import Path
import re

def load_config():
    """Load configuration from config.yaml"""
    try:
        config_path = Path("config.yaml")
        if not config_path.exists():
            print("❌ config.yaml not found")
            return None
            
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config if config else {}
    except Exception as e:
        print(f"❌ Error loading config: {str(e)}")
        return None

def analyze_dsn(dsn):
    """Analyze DSN format and provide recommendations"""
    print("\n🔍 Analyzing DSN format...")
    print(f"DSN: {dsn}")
    
    issues = []
    recommendations = []
    
    # Check if it's a proper Oracle connection string format
    if not dsn.startswith("(description=") and not dsn.startswith("(DESCRIPTION="):
        if ":" in dsn and "/" in dsn:
            # Looks like host:port/service format
            print("✅ DSN appears to be in host:port/service format")
        else:
            issues.append("DSN format doesn't appear to be valid Oracle format")
            recommendations.append("Use format: host:port/service_name or full TNS format")
    else:
        print("✅ DSN appears to be in TNS format")
        
        # Check for common service name patterns
        if "_high.adb.oraclecloud.com" in dsn.lower():
            print("✅ Service name appears to be for Autonomous Database HIGH service")
        elif "_medium.adb.oraclecloud.com" in dsn.lower():
            print("✅ Service name appears to be for Autonomous Database MEDIUM service")
        elif "_low.adb.oraclecloud.com" in dsn.lower():
            print("✅ Service name appears to be for Autonomous Database LOW service")
        else:
            issues.append("Service name doesn't match typical Autonomous DB pattern")
            recommendations.append("Verify service name ends with _high.adb.oraclecloud.com, _medium.adb.oraclecloud.com, or _low.adb.oraclecloud.com")
    
    return issues, recommendations

def check_wallet_setup(config):
    """Check wallet configuration"""
    print("\n🔍 Checking wallet configuration...")
    
    wallet_path = config.get("ORACLE_DB_WALLET_LOCATION")
    wallet_password = config.get("ORACLE_DB_WALLET_PASSWORD")
    
    if not wallet_path:
        print("⚠️  No wallet path configured (ORACLE_DB_WALLET_LOCATION)")
        print("   For Autonomous DB, you typically need a wallet for secure connections")
        return False
    
    wallet_path = Path(wallet_path)
    if not wallet_path.exists():
        print(f"❌ Wallet directory doesn't exist: {wallet_path}")
        return False
    
    # Check for required wallet files
    required_files = ["cwallet.sso", "tnsnames.ora", "sqlnet.ora"]
    missing_files = []
    
    for file in required_files:
        if not (wallet_path / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing wallet files: {', '.join(missing_files)}")
        return False
    
    print("✅ Wallet directory and files found")
    
    if not wallet_password:
        print("⚠️  No wallet password configured (ORACLE_DB_WALLET_PASSWORD)")
        print("   Some wallets require a password")
    
    return True

def test_basic_connection(config):
    """Test basic connection without wallet"""
    print("\n🔍 Testing connection without wallet...")
    
    username = config.get("ORACLE_DB_USERNAME", "ADMIN")
    password = config.get("ORACLE_DB_PASSWORD", "")
    dsn = config.get("ORACLE_DB_DSN", "")
    
    if not password or not dsn:
        print("❌ Missing required credentials")
        return False
    
    try:
        print(f"Attempting connection to: {dsn}")
        print(f"Username: {username}")
        
        conn = oracledb.connect(user=username, password=password, dsn=dsn)
        print("✅ Connection successful without wallet!")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Connection failed: {str(e)}")
        return False

def test_wallet_connection(config):
    """Test connection with wallet"""
    print("\n🔍 Testing connection with wallet...")
    
    username = config.get("ORACLE_DB_USERNAME", "ADMIN")
    password = config.get("ORACLE_DB_PASSWORD", "")
    dsn = config.get("ORACLE_DB_DSN", "")
    wallet_path = config.get("ORACLE_DB_WALLET_LOCATION")
    wallet_password = config.get("ORACLE_DB_WALLET_PASSWORD")
    
    if not wallet_path:
        print("❌ No wallet path configured")
        return False
    
    try:
        print(f"Attempting connection with wallet: {wallet_path}")
        print(f"Username: {username}")
        print(f"DSN: {dsn}")
        
        conn = oracledb.connect(
            user=username, 
            password=password, 
            dsn=dsn,
            config_dir=wallet_path,
            wallet_location=wallet_path,
            wallet_password=wallet_password
        )
        print("✅ Connection successful with wallet!")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Connection failed: {str(e)}")
        return False

def provide_solutions():
    """Provide common solutions for connection issues"""
    print("\n💡 Common Solutions:")
    print("=" * 50)
    
    print("\n1. Download and Configure Wallet:")
    print("   - Go to Oracle Cloud Console")
    print("   - Navigate to your Autonomous Database")
    print("   - Click 'Database Connection'")
    print("   - Download Client Credentials (Wallet)")
    print("   - Extract to a folder (e.g., ./wallet)")
    print("   - Update config.yaml with:")
    print("     ORACLE_DB_WALLET_LOCATION: ./wallet")
    print("     ORACLE_DB_WALLET_PASSWORD: your_wallet_password")
    
    print("\n2. Verify Service Name:")
    print("   - Check tnsnames.ora in your wallet for correct service names")
    print("   - Use format: dbname_high, dbname_medium, or dbname_low")
    print("   - Example: mydb_high.adb.oraclecloud.com")
    
    print("\n3. Check Database Status:")
    print("   - Ensure your Autonomous Database is running (not stopped)")
    print("   - Check if there are any maintenance windows")
    
    print("\n4. Network Connectivity:")
    print("   - Ensure port 1522 is open for outbound connections")
    print("   - Check if you're behind a corporate firewall")
    
    print("\n5. Alternative DSN Formats to Try:")
    print("   - Simple format: hostname:1522/service_name")
    print("   - Full TNS format from tnsnames.ora")

def main():
    print("🔧 Oracle DB Connection Diagnostic Tool")
    print("=" * 50)
    
    # Load configuration
    config = load_config()
    if not config:
        print("\n❌ Cannot proceed without valid config.yaml")
        provide_solutions()
        return
    
    # Check required credentials
    required_fields = ["ORACLE_DB_USERNAME", "ORACLE_DB_PASSWORD", "ORACLE_DB_DSN"]
    missing_fields = [field for field in required_fields if not config.get(field)]
    
    if missing_fields:
        print(f"\n❌ Missing required fields in config.yaml: {', '.join(missing_fields)}")
        provide_solutions()
        return
    
    print("✅ Basic configuration found")
    
    # Analyze DSN
    dsn_issues, dsn_recommendations = analyze_dsn(config["ORACLE_DB_DSN"])
    
    # Check wallet setup
    wallet_configured = check_wallet_setup(config)
    
    # Test connections
    basic_success = test_basic_connection(config)
    
    if wallet_configured:
        wallet_success = test_wallet_connection(config)
    else:
        wallet_success = False
    
    # Summary and recommendations
    print("\n📋 Summary:")
    print("=" * 50)
    
    if basic_success or wallet_success:
        print("✅ Connection successful!")
        if wallet_success:
            print("   Recommendation: Use wallet-based connection for production")
        else:
            print("   Recommendation: Consider setting up wallet for enhanced security")
    else:
        print("❌ All connection attempts failed")
        
        if dsn_issues:
            print("\n🔧 DSN Issues Found:")
            for issue in dsn_issues:
                print(f"   - {issue}")
            print("\n🔧 DSN Recommendations:")
            for rec in dsn_recommendations:
                print(f"   - {rec}")
        
        if not wallet_configured:
            print("\n🔧 Wallet Issues:")
            print("   - No wallet configured or wallet files missing")
            print("   - Autonomous DB typically requires wallet for secure connections")
        
        provide_solutions()

if __name__ == "__main__":
    main()
