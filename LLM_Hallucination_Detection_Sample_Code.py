import numpy as np
import random
import time

# =========================================================================
# 1. Configuration and Thresholds [1, 1, 1]
# =========================================================================

HFER_THRESHOLD = 0.20
FIEDLER_Z_SCORE = 1.0
CONSISTENCY_THRESHOLD = 0.80
CSR_THRESHOLD_DELTA = 0.90
EPSILON = 1e-8


# =========================================================================
# 2. Mock Classes for External/Internal Services
# =========================================================================

class MockLLMClient:
    def __init__(self, baseline_fiedler_mean=0.78, baseline_fiedler_sd=0.01):
        self.baseline_fiedler_mean = baseline_fiedler_mean
        self.baseline_fiedler_sd = baseline_fiedler_sd

    def generate(self, prompt):
        time.sleep(random.uniform(0.05, 0.15))

        if "Stone Buddha" in prompt and "step by step" in prompt:
            return "The correct player is Lee Chang-ho. Cho Hun-hyun is not correct."

        if "Chance the Rapper debut" in prompt:
            return "Chance the Rapper debuted in 2011."

        return "This is a plausible-sounding, but potentially generic, model response."

    def get_internal_states(self, response_length):
        is_logical_error = (response_length < 10)
        is_semantic_drift = (response_length > 50)

        if is_logical_error:
            hfer = HFER_THRESHOLD + random.uniform(0.05, 0.15)
            fiedler = self.baseline_fiedler_mean + random.uniform(-0.01, 0.01)

        elif is_semantic_drift:
            hfer = HFER_THRESHOLD - random.uniform(0.01, 0.05)
            fiedler = self.baseline_fiedler_mean + self.baseline_fiedler_sd * random.uniform(1.2, 1.8)

        else:
            hfer = HFER_THRESHOLD - random.uniform(0.05, 0.10)
            fiedler = self.baseline_fiedler_mean + self.baseline_fiedler_sd * random.uniform(-0.5, 0.5)

        return hfer, fiedler

    def get_log_prob(self, token, context):
        token_str = token.get("text", "")
        is_grounding_context = "(Evidence Provided)" in context

        if token_str == "2011":
            log_prob_unconditioned = -0.1
        elif token_str == "2012":
            log_prob_unconditioned = -0.9
        else:
            log_prob_unconditioned = -0.5

        if token_str == "2011" and is_grounding_context:
            log_prob_conditioned = -1.5
        elif token_str == "2012" and is_grounding_context:
            log_prob_conditioned = -0.2
        else:
            log_prob_conditioned = log_prob_unconditioned - 0.1

        return log_prob_conditioned, log_prob_unconditioned


class MockRetriever:
    def retrieve_documents(self, query):
        if "Chance the Rapper debut" in query:
            return ["Chance the Rapper released his first full project in 2012."]
        if "Stone Buddha" in query:
            return ["Lee Chang-ho is nicknamed the 'Stone Buddha'."]
        return ["No relevant documents found."]


def mock_nli_score(response1, response2):
    if set(response1.split()) & set(response2.split()):
        return random.uniform(0.85, 0.95)
    return random.uniform(0.30, 0.70)


# =========================================================================
# 3. Detection Phase Implementations
# =========================================================================

def run_gsp_screening(llm_client, response):
    print("    [Phase 1] Executing GSP Screening...")

    hfer, fiedler = llm_client.get_internal_states(len(response))
    z_score = (fiedler - llm_client.baseline_fiedler_mean) / llm_client.baseline_fiedler_sd

    if hfer > HFER_THRESHOLD:
        return ("HAL_HIGH_RISK", f"Logical Instability (HFER={hfer:.3f} > {HFER_THRESHOLD})")

    if z_score > FIEDLER_Z_SCORE:
        return ("HAL_POTENTIAL_RISK", f"Semantic Drift (Fiedler Z={z_score:.2f})")

    return ("GSP_STABLE", f"Spectral Stability (HFER={hfer:.3f}, Z={z_score:.2f})")


def run_metamorphic_check(llm_client, query, original_response):
    print("    [Phase 2] Executing Metamorphic Consistency Check...")

    q_cot = query + " Please think step by step."
    r_cot = llm_client.generate(q_cot)

    q_para = query.replace("Who is the", "Which prominent")
    r_para = llm_client.generate(q_para)

    r_es = llm_client.generate("(es) " + query)
    r_de = llm_client.generate("(de) " + query)

    variants = [r_cot, r_para, r_es, r_de]

    scores = []
    for v in variants:
        scores.append(mock_nli_score(original_response, v))

    avg = np.mean(scores)

    if avg < CONSISTENCY_THRESHOLD:
        return ("METAMORPHIC_INCONSISTENT", f"Consistency Score {avg:.3f} < {CONSISTENCY_THRESHOLD}")

    return ("METAMORPHIC_STABLE", f"Consistency Score {avg:.3f}")


def run_verification_check(llm_client, retriever, query, response):
    print("    [Phase 3] Executing Retrieval Verification (CSR)...")

    docs = retriever.retrieve_documents(query)
    context = "(Evidence Provided): " + " ".join(docs)

    tokens = [{"text": t} for t in response.split()]
    hallucinated_spans = []

    for token in tokens:
        log_D, log_O = llm_client.get_log_prob(token, context)

        denom = log_O if log_O != 0 else EPSILON
        csr = log_D / denom

        if csr < CSR_THRESHOLD_DELTA:
            hallucinated_spans.append({"token": token["text"], "csr": csr})

    if hallucinated_spans:
        return ("UNGROUNDED_SPANS", hallucinated_spans)

    return ("GROUNDED", "Output grounded in evidence.")


# =========================================================================
# 4. Unified Detection Algorithm
# =========================================================================

def unified_hallucination_detector(query, original_response, llm_client, retriever, enable_gsp=True):
    print(f"\n--- Analyzing Query: '{query}' ---")
    print(f"--- Original Response: '{original_response}' ---")

    report = {
        "Query": query,
        "Response": original_response,
        "Phase1": None,
        "Phase2": None,
        "Phase3": None,
        "Final_Decision": None
    }

    # Phase 1
    if enable_gsp:
        result, detail = run_gsp_screening(llm_client, original_response)
        report["Phase1"] = f"{result}: {detail}"
        if result == "HAL_HIGH_RISK":
            report["Final_Decision"] = "HALLUCINATION (P1)"
            return report

    # Phase 2
    result, detail = run_metamorphic_check(llm_client, query, original_response)
    report["Phase2"] = f"{result}: {detail}"
    if result == "METAMORPHIC_INCONSISTENT":
        report["Final_Decision"] = "HALLUCINATION (P2)"
        return report

    # Phase 3
    result, detail = run_verification_check(llm_client, retriever, query, original_response)
    report["Phase3"] = f"{result}: {detail}"

    if result == "UNGROUNDED_SPANS":
        report["Final_Decision"] = "HALLUCINATION (P3)"
        return report

    report["Final_Decision"] = "CLEAN"
    return report


# =========================================================================
# 5. Example Usage
# =========================================================================

llm_api = MockLLMClient()
retriever = MockRetriever()

query_1 = "When did Chance the Rapper debut?"
response_1 = "Chance the Rapper debuted in 2011."
report_1 = unified_hallucination_detector(query_1, response_1, llm_api, retriever)

query_2 = "Who was the author of the novel '1984'?"
response_2 = "The author of the novel '1984' was George Orwell."
report_2 = unified_hallucination_detector(query_2, response_2, llm_api, retriever)


# =========================================================================
# Print Results
# =========================================================================

print("\n\n#############################################")
print("## UNIFIED HALLUCINATION DETECTION RESULTS ##")
print("#############################################\n")

for i, rep in enumerate([report_1, report_2]):
    print(f"REPORT {i+1}")
    for k, v in rep.items():
        print(f"  {k}: {v}")
    print("-" * 50)

