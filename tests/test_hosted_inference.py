import unittest
from decimal import Decimal
from research.external_eval.hosted_inference import cost, extract, ledger_state, payload, reserve

class HostedInferenceTests(unittest.TestCase):
    def test_no_metadata_or_secrets_in_payload(self):
        row={"request_id":"private","system":"classify","user":"example","label":1}
        for provider in ("openai","claude","deepseek"):
            body=payload(provider,row)
            self.assertNotIn("private",str(body))
            self.assertNotIn("label",body)

    def test_provider_cost(self):
        self.assertEqual(cost("openai",500000,200000),Decimal("3"))
        self.assertEqual(cost("deepseek",500000,200000),Decimal(".39"))
        with self.assertRaises(ValueError):
            cost("claude",-1,0)

    def test_mock_openai_usage(self):
        response=extract("openai",{"model":"gpt-6.2-sol","output":[{"type":"message","content":[{"type":"output_text","text":"{}"}]}],"usage":{"input_tokens":100,"output_tokens":30}})
        self.assertEqual(response["raw"],"{}")
        self.assertEqual(response["estimated_cost_usd"],"0.0005")

    def test_mock_claude_and_deepseek(self):
        self.assertEqual(extract("claude",{"content":[{"type":"thinking","thinking":"ignore"},{"type":"text","text":"{}"}],"usage":{"input_tokens":100,"output_tokens":20}})["raw"],"{}")
        self.assertEqual(extract("deepseek",{"choices":[{"message":{"content":"{}"}}],"usage":{"prompt_tokens":100,"completion_tokens":20}})["raw"],"{}")

    def test_reservation_survives_failure(self):
        pending,complete,spent=ledger_state([{"event":"reserve","request_id":"a","amount":"0.1"}])
        self.assertEqual(pending,{"a":Decimal(".1")})
        self.assertFalse(complete)
        self.assertEqual(spent,0)
        with self.assertRaises(ValueError):
            ledger_state([{"event":"complete","request_id":"a","response":{}}])

    def test_reserve_and_complete(self):
        row={"event":"reserve","request_id":"a","amount":"0.1"}
        pending,complete,spent=ledger_state([row,{"event":"complete","request_id":"a","response":{"estimated_cost_usd":"0.02"}}])
        self.assertFalse(pending)
        self.assertEqual(spent,Decimal(".02"))
        self.assertIn("a",complete)
        self.assertGreater(reserve("openai",{"system":"a","user":"b"}),0)

if __name__=="__main__":
    unittest.main()
