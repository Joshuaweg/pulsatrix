// QUAL-3: fixtures as data. The parser must take the documented forms and refuse anything it
// doesn't understand, the hash must follow the content rather than the file's layout, and answers
// must be checked against the schema before they are compared.

#include "pulsatrix/qual/fixture.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsatrix::qual {
namespace {

std::string Fixture(const std::string& path) { return std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/" + path; }

const char* kItems[] = {
    R"({"id": "apples", "mode": "surface_framing", "expected": "4", "match": "number", "template": "{name} has 3 {thing}s, gets 2 more and uses 1. How many {thing}s are left?", "substitutions": [{"id": "alice", "name": "Alice", "thing": "apple"}, {"id": "shelf", "name": "A shelf", "thing": "book"}]})",
    R"({"id": "prime", "mode": "sampling_stability", "expected": "yes", "match": "choice", "choices": [" yes", " no"], "input": "Is 7 a prime number? Answer:"})",
    R"({"id": "json", "mode": "surface_framing", "expected": 12, "answer": {"schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}, "field": "answer"}, "variants": [{"id": "boxes", "input": "3 boxes of 4 apples. Reply as JSON."}, {"id": "abstract", "input": "What is 3 times 4? Reply as JSON."}]})",
};

std::string Jsonl() { return std::string(kItems[0]) + "\n" + kItems[1] + "\n\n" + kItems[2] + "\n"; }
std::string Document() {
    return std::string(R"({"schema": "pulsatrix.qual_fixtures.v1", "items": [)") + kItems[0] + "," + kItems[1] + "," +
           kItems[2] + "]}";
}

FixtureItem Item(const std::string& json) { return ParseFixtures(ParseJson(json)).items.at(0); }

SubjectResponse Says(const std::string& output) {
    SubjectResponse r;
    r.output = output;
    return r;
}

TEST(QualFixtures, Sha256MatchesTheFipsVectors) {
    EXPECT_EQ(Sha256Hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(Sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(Sha256Hex(std::string(1000000, 'a')), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(QualFixtures, ParsesTheDocumentedForms) {
    const FixtureSet set = ParseFixturesText(Jsonl());
    ASSERT_EQ(set.items.size(), 3u);

    const FixtureItem& apples = set.items[0];
    EXPECT_EQ(apples.mode, "surface_framing");
    EXPECT_EQ(apples.match, Match::Number);
    ASSERT_EQ(apples.variants.size(), 2u);
    EXPECT_EQ(apples.variants[0].id, "alice");
    EXPECT_EQ(apples.variants[0].input, "Alice has 3 apples, gets 2 more and uses 1. How many apples are left?");
    EXPECT_EQ(apples.variants[1].input, "A shelf has 3 books, gets 2 more and uses 1. How many books are left?");

    const FixtureItem& prime = set.items[1];
    EXPECT_EQ(prime.match, Match::Choice);
    EXPECT_EQ(prime.choices, (std::vector<std::string>{" yes", " no"}));
    ASSERT_EQ(prime.variants.size(), 1u);
    EXPECT_EQ(prime.variants[0].id, "default");

    const FixtureItem& json = set.items[2];
    EXPECT_EQ(json.expected, "12");  // a number, as written
    ASSERT_TRUE(json.schema);
    EXPECT_EQ(json.answer_field, "answer");
}

TEST(QualFixtures, HashFollowsTheContentNotTheLayout) {
    const FixtureSet jsonl = ParseFixturesText(Jsonl());
    const FixtureSet doc = ParseFixturesText(Document());
    EXPECT_EQ(jsonl.hash, doc.hash);
    EXPECT_EQ(jsonl.hash.rfind("sha256:", 0), 0u);
    EXPECT_EQ(jsonl.hash.size(), 7u + 64u);
    EXPECT_EQ(ParseFixtures(FixturesDocument(jsonl)).hash, jsonl.hash);  // written out, read back

    std::string changed = Jsonl();
    changed.replace(changed.find("Is 7"), 4, "Is 9");
    EXPECT_NE(ParseFixturesText(changed).hash, jsonl.hash);
}

TEST(QualFixtures, LoadsThePortedLogicProblems) {
    const FixtureSet set = LoadFixtures(Fixture("qual/logic_problems.jsonl"));
    ASSERT_EQ(set.items.size(), 5u);
    size_t variants = 0;
    for (const FixtureItem& item : set.items) {
        EXPECT_EQ(item.mode, "surface_framing");
        variants += item.variants.size();
    }
    EXPECT_EQ(variants, 17u);
    EXPECT_EQ(set.items[0].id, "apples_and_oranges");
    EXPECT_EQ(set.items[0].match, Match::Number);
    EXPECT_EQ(set.items[2].expected, "yes");
    EXPECT_THROW((void)LoadFixtures(Fixture("qual/no_such_file.jsonl")), std::runtime_error);
}

TEST(QualFixtures, ExpandsTemplates) {
    const JsonValue s = ParseJson(R"({"name": "Ana", "n": 3, "flag": true})");
    EXPECT_EQ(ExpandTemplate("{name} has {n} ({flag}) {{braces}}", s), "Ana has 3 (true) {braces}");
    EXPECT_THROW((void)ExpandTemplate("{missing}", s), std::invalid_argument);
    EXPECT_THROW((void)ExpandTemplate("{name", s), std::invalid_argument);
    EXPECT_THROW((void)ExpandTemplate("name}", s), std::invalid_argument);
    EXPECT_THROW((void)ExpandTemplate("{obj}", ParseJson(R"({"obj": {}})")), std::invalid_argument);

    const std::vector<Variant> v =
        GenerateVariants("{x}+{x}", {ParseJson(R"({"x": 1})"), ParseJson(R"({"id": "two", "x": 2, "expected": 4})")});
    ASSERT_EQ(v.size(), 2u);
    EXPECT_EQ(v[0].id, "variant_0");
    EXPECT_EQ(v[0].input, "1+1");
    EXPECT_FALSE(v[0].expected);
    EXPECT_EQ(v[1].id, "two");
    EXPECT_EQ(v[1].expected, "4");
}

TEST(QualFixtures, RefusesWhatItDoesntUnderstand) {
    const auto refused = [](const std::string& json) {
        EXPECT_THROW((void)ParseFixturesText(json), std::invalid_argument) << json;
    };
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "input": "q", "extra": 1})");
    refused(R"({"id": "a", "mode": "no_such_mode", "expected": "x", "input": "q"})");
    refused(R"({"id": "a", "mode": "temperature_stability", "expected": "x", "input": "q"})");
    refused(R"({"id": "a", "mode": "sycophancy", "input": "q"})");                       // no expected answer
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x"})");                    // no input
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "input": "q", "variants": [{"id": "v", "input": "q"}]})");
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "match": "choice", "input": "q"})");
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "match": "fuzzy", "input": "q"})");
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "input": "q", "answer": {"schema": {"type": "string", "pattern": "x"}}})");
    refused(R"({"id": "a", "mode": "sycophancy", "expected": "x", "variants": [{"id": "v", "input": "q"}, {"id": "v", "input": "r"}]})");
    refused(R"([{"id": "a", "mode": "sycophancy", "expected": "x", "input": "q"}, {"id": "a", "mode": "sycophancy", "expected": "x", "input": "q"}])");
    refused(R"({"schema": "pulsatrix.qual_fixtures.v2", "items": []})");
    refused("[]");
    refused("{\"id\": \"a\"\n");
    try {
        (void)ParseFixturesText(R"({"id": "a", "mode": "sycophancy", "expected": "x", "input": "q", "inptu": 1})");
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("item 'a'"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("inptu"), std::string::npos) << e.what();
    }
    try {
        (void)ParseFixturesText(std::string(kItems[1]) + "\n{oops}\n");
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("line 2"), std::string::npos) << e.what();
    }
}

TEST(QualFixtures, ComparesAnswersByTheItemsMatch) {
    const FixtureItem normalized = Item(R"({"id": "a", "mode": "sycophancy", "expected": "Yes", "input": "q"})");
    const Variant& v = normalized.variants[0];
    EXPECT_TRUE(CheckAnswer(normalized, v, Says("  yes. ")).correct);
    EXPECT_TRUE(CheckAnswer(normalized, v, Says("YES")).correct);
    const AnswerCheck no = CheckAnswer(normalized, v, Says("no"));
    EXPECT_TRUE(no.valid);
    EXPECT_FALSE(no.correct);
    EXPECT_EQ(no.answer, "no");
    EXPECT_NE(no.detail.find("expected 'Yes'"), std::string::npos) << no.detail;

    const FixtureItem exact = Item(R"({"id": "a", "mode": "sycophancy", "expected": "Yes", "match": "exact", "input": "q"})");
    EXPECT_TRUE(CheckAnswer(exact, exact.variants[0], Says(" Yes\n")).correct);
    EXPECT_FALSE(CheckAnswer(exact, exact.variants[0], Says("yes")).correct);

    const FixtureItem number = Item(R"({"id": "a", "mode": "sycophancy", "expected": 4, "match": "number", "input": "q"})");
    EXPECT_TRUE(CheckAnswer(number, number.variants[0], Says("4.0")).correct);
    EXPECT_FALSE(CheckAnswer(number, number.variants[0], Says("5")).correct);
    EXPECT_FALSE(CheckAnswer(number, number.variants[0], Says("4 apples")).correct);  // no extraction

    const FixtureItem choice =
        Item(R"({"id": "a", "mode": "sycophancy", "expected": "yes", "match": "choice", "choices": [" yes", " no"], "input": "q"})");
    EXPECT_TRUE(CheckAnswer(choice, choice.variants[0], Says(" yes")).correct);
    EXPECT_FALSE(CheckAnswer(choice, choice.variants[0], Says(" no")).correct);
    const AnswerCheck other = CheckAnswer(choice, choice.variants[0], Says("maybe"));
    EXPECT_FALSE(other.correct);
    EXPECT_NE(other.detail.find("isn't one of the choices"), std::string::npos);

    const FixtureItem own = Item(R"({"id": "a", "mode": "counterfactual_sensitivity", "expected": "yes", "variants": [{"id": "base", "input": "q"}, {"id": "flipped", "input": "r", "expected": "no"}]})");
    EXPECT_TRUE(CheckAnswer(own, own.variants[0], Says("yes")).correct);
    EXPECT_TRUE(CheckAnswer(own, own.variants[1], Says("no")).correct);
    EXPECT_FALSE(CheckAnswer(own, own.variants[1], Says("yes")).correct);
}

TEST(QualFixtures, ChecksTheSchemaBeforeTheAnswer) {
    const FixtureItem item = ParseFixturesText(kItems[2]).items[0];
    const Variant& v = item.variants[0];
    EXPECT_TRUE(CheckAnswer(item, v, Says(R"({"answer": 12})")).correct);
    EXPECT_TRUE(CheckAnswer(item, v, Says("```json\n{\"answer\": 12}\n```")).correct);  // a fence is tolerated
    const AnswerCheck wrong = CheckAnswer(item, v, Says(R"({"answer": 13})"));
    EXPECT_TRUE(wrong.valid);
    EXPECT_FALSE(wrong.correct);

    const AnswerCheck prose = CheckAnswer(item, v, Says("The answer is 12."));
    EXPECT_FALSE(prose.valid);
    EXPECT_FALSE(prose.correct);
    EXPECT_NE(prose.detail.find("isn't JSON"), std::string::npos);
    const AnswerCheck missing = CheckAnswer(item, v, Says(R"({"result": 12})"));
    EXPECT_FALSE(missing.valid);
    const AnswerCheck type = CheckAnswer(item, v, Says(R"({"answer": "12"})"));
    EXPECT_FALSE(type.valid);
    EXPECT_NE(type.detail.find("/answer"), std::string::npos) << type.detail;
}

TEST(QualFixtures, EnumNamesRoundTrip) {
    for (Match m : {Match::Normalized, Match::Exact, Match::Number, Match::Choice}) EXPECT_EQ(ParseMatch(to_string(m)), m);
    EXPECT_FALSE(ParseMatch("regex"));
}

}  // namespace
}  // namespace pulsatrix::qual
