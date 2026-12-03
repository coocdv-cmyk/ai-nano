from omega_g.documents import DocumentBlock, blocks_from_payload


def test_blocks_from_payload_handles_blocks_and_preserves_provenance():
    payload = {"blocks": [
        {"text": "Hello world", "type": "paragraph", "page": 1, "bbox": [1, 2, 3, 4], "confidence": 0.9},
        {"text": "", "type": "figure"},
        {"content": "جدول مالي", "block_type": "table", "page_number": 2, "bbox": {"x": 1, "y": 1, "w": 5, "h": 5}},
    ]}
    blocks = blocks_from_payload(payload, source="scan.pdf")
    assert len(blocks) == 2
    assert blocks[0].text == "Hello world" and blocks[0].block_type == "paragraph"
    assert blocks[0].bbox == (1.0, 2.0, 3.0, 4.0) and blocks[0].confidence == 0.9
    assert blocks[1].block_type == "table" and blocks[1].page == 2
    assert blocks[1].source == "scan.pdf"


def test_plain_text_fallback_and_to_dict():
    blocks = blocks_from_payload("just text", source="page")
    assert blocks == [DocumentBlock("just text", "text", 0, None, "page")]
    assert blocks[0].to_dict()["source"] == "page"
