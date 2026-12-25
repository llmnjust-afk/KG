"""Invented English comments exercising conservative stance extraction."""

import unittest

from kgor.afd_explicit_stance import explicit_stance


class ExplicitStanceTests(unittest.TestCase):
    def check(self, expected, *comments):
        for comment in comments:
            with self.subTest(comment=comment):
                self.assertEqual(explicit_stance(comment), expected)

    def test_direct_declarations_and_sentence_boundaries(self):
        self.check(-1, "Keep", "* '''Keep''' — independent sources exist.",
                   "I found a detailed review. Keep.", "**KEEP** per the new sources.",
                   "More information.\n  :* '''Keep''' The subject has independent coverage.",
                   ":* '''Comment''': Keep because the subject is notable.",
                   "More sources found.\n: <strong>Keep</strong> This meets the criteria.")
        self.check(1, "Delete. No sources.", "'''Delete''' – insufficient coverage.",
                   "* '''Delete''' Fails verification.", "'''Delete''' No reliable sources.",
                   "**Delete**: trivial mentions.", "<b>Delete</b> The article fails verification.",
                   "I checked the references. Delete!")

    def test_self_identified_vote(self):
        self.check(-1, "I vote to keep.", "My vote is '''Keep'''.", "I vote for keep.",
                   "   : I   vote\tto  keep it.",
                   "I vote to keep the article because coverage is extensive.")
        self.check(1, "My vote is delete", "my vote: delete.", "I vote delete.",
                   "I vote to delete this page.", "I vote to delete it.")

    def test_reported_speech_and_quotations(self):
        self.check(None, "Someone else wants to keep.", "Their vote is delete.",
                   "They said:\nKeep.", "The suggestion was:\n'''Delete'''",
                   '> Keep.', '“Delete.”', '&quot;Keep&quot;', "''Delete''",
                   "<blockquote>Keep.</blockquote>", "{{quote|Delete}}",
                   "They wrote. I vote to keep.", "Delete, says another editor.")

    def test_negated_or_tentative(self):
        self.check(None, "I do not vote to keep.", "My vote is not delete.",
                   "Keep? I am unsure.", "Delete. Actually, no.", "Keep. I don't mean it.",
                   "I wouldn’t vote to delete.", "Keep, unless better evidence emerges.",
                   "I vote delete, pending new sources.", "Delete subject to review.",
                   "Delete if unresolved.", "Keep. Provided we obtain a citation.",
                   "Perhaps keep.", "I would vote to keep.", "Keep. Maybe.", "Delete! Just kidding.")

    def test_revised_or_struck(self):
        self.check(None, "<s>Keep.</s>", "<del class='old'>Delete.</del>",
                   "<STRIKE>Keep</STRIKE>", "~~Delete~~", "Keep. <s>Old reason</s>",
                   "I voted to keep.", "My previous vote was delete.", "I changed my mind. Keep.",
                   "Delete. I withdraw my earlier position.", "VOTE. Keep.")

    def test_alternatives_and_conflicts(self):
        self.check(None, "Keep. Delete.", "Delete or merge.", "Keep and redirect.",
                   "Delete. Alternatively, move the article.", "Keep. I support deletion.",
                   "My vote is delete. But I could also accept a merge.", "Keep. Keep.",
                   "Keep as a section in another article.", "Keep as part of this page.")

    def test_no_reliable_article_stance(self):
        self.check(None, "", "   ", "VOTE", "I need more information.", "Keeping records matters.",
                   "Keep in mind the deadline.", "**Keep** this comment visible.",
                   "Delete the duplicate sentence.", "I vote to delete the note.",
                   "Keepers of the record.", "Undelete.", "It deserves a separate article.")

    def test_formatted_choice_distinct_from_its_rationale(self):
        self.check(1, "*Delete: The subject does not have independent coverage. Where is it?",
                   "Insufficient evidence of notability, I say delete it. --")
        self.check(-1, "Keep: It is short but well sourced. A strong keep.",
                   'Keep: There are sources. <small><span class="autosigned">signature')
        self.check(None, "Keep: pending new sources.", "Delete: I changed my mind.",
                   "Delete: I prefer retention.", "Keep: actually, no.",
                   "Keep: This is not my position.", "They said, I say keep it.",
                   "Delete: I vote for a merge.", "Delete: I don't agree.",
                   "Delete: Maybe keep it.", "If that fails, I say delete it.")


if __name__ == "__main__":
    unittest.main()
