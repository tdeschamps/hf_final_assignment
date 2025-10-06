"""
File Processor Tool - Basic file reading
Assumes dependencies exist, no fallback complexity
"""

import os
import json
import logging
from typing import Dict, Any

# Assume dependencies exist - fail fast if not
import pandas as pd
import PyPDF2

logger = logging.getLogger(__name__)


class FileProcessor:
    """Simple file processor for various formats"""

    def process_file(self, file_path: str) -> Dict[str, Any]:
        """Process file based on extension"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext in ['.txt', '.md', '.py', '.js', '.html', '.css']:
            return self._process_text_file(file_path)
        elif file_ext == '.json':
            return self._process_json_file(file_path)
        elif file_ext == '.csv':
            return self._process_csv_file(file_path)
        elif file_ext in ['.xlsx', '.xls']:
            return self._process_excel_file(file_path)
        elif file_ext == '.pdf':
            return self._process_pdf_file(file_path)
        else:
            return self._process_generic_file(file_path)

    def _process_text_file(self, file_path: str) -> Dict[str, Any]:
        """Process text-based files"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return {
            "content": content,
            "char_count": len(content),
            "line_count": content.count('\n') + 1,
            "word_count": len(content.split()),
            "file_type": "text"
        }

    def _process_json_file(self, file_path: str) -> Dict[str, Any]:
        """Process JSON files"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return {
            "data": data,
            "structure": self._analyze_json_structure(data),
            "file_type": "json"
        }

    def _process_csv_file(self, file_path: str) -> Dict[str, Any]:
        """Process CSV files using pandas"""
        df = pd.read_csv(file_path)

        return {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "column_names": list(df.columns),
            "sample_data": df.head().to_dict(),
            "data_types": df.dtypes.to_dict(),
            "content": df.to_string(),
            "file_type": "csv"
        }

    def _process_excel_file(self, file_path: str) -> Dict[str, Any]:
        """Process Excel files using pandas"""
        excel_file = pd.ExcelFile(file_path)
        sheet_names = excel_file.sheet_names

        sheets_data = {}
        for sheet_name in sheet_names[:3]:  # Limit to first 3 sheets
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            sheets_data[sheet_name] = {
                "rows": df.shape[0],
                "columns": df.shape[1],
                "column_names": list(df.columns),
                "sample_data": df.head().to_dict()
            }

        # Create summary content
        content_summary = f"Excel file with {len(sheet_names)} sheet(s): {', '.join(sheet_names)}\n"
        for sheet_name, sheet_data in sheets_data.items():
            content_summary += f"Sheet '{sheet_name}': {sheet_data['rows']} rows, {sheet_data['columns']} columns\n"

        return {
            "sheet_names": sheet_names,
            "total_sheets": len(sheet_names),
            "sheets_data": sheets_data,
            "content": content_summary,
            "file_type": "excel"
        }

    def _process_pdf_file(self, file_path: str) -> Dict[str, Any]:
        """Process PDF files using PyPDF2"""
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"

        return {
            "content": text,
            "page_count": len(reader.pages),
            "char_count": len(text),
            "file_type": "pdf"
        }

    def _process_generic_file(self, file_path: str) -> Dict[str, Any]:
        """Process unknown file types as text"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return {
                "content": content[:1000],  # First 1000 chars
                "file_size": os.path.getsize(file_path),
                "file_type": "generic_text"
            }
        except UnicodeDecodeError:
            return {
                "content": "[Binary file - cannot read as text]",
                "file_size": os.path.getsize(file_path),
                "file_type": "binary"
            }

    def _analyze_json_structure(self, data: Any, max_depth: int = 3) -> Dict[str, Any]:
        """Analyze JSON structure"""
        if max_depth <= 0:
            return {"type": "max_depth_reached"}

        if isinstance(data, dict):
            return {
                "type": "object",
                "keys": list(data.keys())[:10],  # First 10 keys
                "key_count": len(data)
            }
        elif isinstance(data, list):
            return {
                "type": "array",
                "length": len(data),
                "sample_element": self._analyze_json_structure(data[0], max_depth-1) if data else None
            }
        else:
            return {"type": type(data).__name__}
