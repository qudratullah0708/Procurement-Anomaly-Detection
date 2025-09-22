import requests
import json
from pprint import pprint

# API endpoint
API_URL = "http://localhost:8001/detect_enhanced"

def test_risk_factors():
    """Test the risk factors feature with different procurement scenarios"""
    print("Testing risk factors with different procurement scenarios...")
    
    # Test cases designed to trigger specific risk factors
    test_cases = [
        {
            "name": "Single Bidder Case",
            "data": {
                "tender_id": "TND-SINGLE",
                "tender_finalprice": 100000,
                "tender_estimatedprice": 100000,
                "tender_recordedbidscount": 1,
                "tender_proceduretype": "OPEN"
            }
        },
        {
            "name": "Negotiated Procedure Case",
            "data": {
                "tender_id": "TND-NEGOTIATED",
                "tender_finalprice": 100000,
                "tender_estimatedprice": 100000,
                "tender_recordedbidscount": 3,
                "tender_proceduretype": "NEGOTIATED_WITHOUT_PUBLICATION"
            }
        },
        {
            "name": "Price Deviation Case",
            "data": {
                "tender_id": "TND-PRICE-DEV",
                "tender_finalprice": 200000,
                "tender_estimatedprice": 100000,
                "tender_recordedbidscount": 3,
                "tender_proceduretype": "OPEN"
            }
        },
        {
            "name": "Suspicious Match Case",
            "data": {
                "tender_id": "TND-MATCH",
                "tender_finalprice": 100000,
                "tender_estimatedprice": 100000.5,
                "tender_recordedbidscount": 3,
                "tender_proceduretype": "OPEN"
            }
        },
        {
            "name": "Multiple Risk Factors Case",
            "data": {
                "tender_id": "TND-MULTI",
                "tender_finalprice": 200000,
                "tender_estimatedprice": 100000,
                "tender_recordedbidscount": 1,
                "tender_proceduretype": "NEGOTIATED_WITHOUT_PUBLICATION"
            }
        }
    ]
    
    # Test each case
    for case in test_cases:
        print(f"\n{'-'*40}")
        print(f"Testing: {case['name']}")
        payload = {"records": [case["data"]]}
        
        try:
            response = requests.post(API_URL, json=payload)
            response.raise_for_status()
            result = response.json()[0]
            
            print(f"Risk Score: {result['risk_score']:.2f}")
            print(f"Risk Level: {result['risk_level']}")
            print(f"Risk Factors: {result['risk_factors']}")
            
        except Exception as e:
            print(f"Error: {str(e)}")

def test_batch_upload():
    """Test the batch upload with risk factor summary"""
    print("\n\nTesting batch upload with risk factor summary...")
    
    # Create a batch of records with various risk factors
    records = []
    
    # Add 20 records with different combinations of risk factors
    for i in range(20):
        # Create different combinations of procurement attributes
        record = {
            "tender_id": f"TND-BATCH-{i+1:03d}",
            "tender_finalprice": 100000 * (1 + (i % 5) * 0.1),  # Vary price
            "tender_estimatedprice": 100000,
            "tender_recordedbidscount": (i % 5) + 1,  # 1-5 bidders
            "tender_proceduretype": ["OPEN", "RESTRICTED", "NEGOTIATED_WITH_PUBLICATION", "NEGOTIATED_WITHOUT_PUBLICATION"][i % 4]
        }
        records.append(record)
    
    # Create a CSV file with the records
    import pandas as pd
    df = pd.DataFrame(records)
    csv_file = "batch_test.csv"
    df.to_csv(csv_file, index=False)
    
    # Upload the CSV file
    try:
        with open(csv_file, 'rb') as f:
            files = {'file': (csv_file, f, 'text/csv')}
            response = requests.post("http://localhost:8001/upload_enhanced", files=files)
            response.raise_for_status()
            result = response.json()
            
            print("\nBatch Upload Results:")
            print(f"Total Records: {result['total_records']}")
            print(f"Anomaly Count: {result['anomaly_count']} ({result['anomaly_percentage']:.2f}%)")
            print(f"Risk Distribution: {result['risk_distribution']}")
            print("\nRisk Factor Summary:")
            for factor, count in result['risk_factor_summary'].items():
                print(f"  {factor}: {count} records")
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    test_risk_factors()
    test_batch_upload()

