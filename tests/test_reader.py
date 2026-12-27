import pytest

from genesis.agent import Genesis
from genesis.bench import babi
from genesis.chat import ChatEngine
from genesis.reader import FrameLexicon, Reader, Story, induce_frame, match
from genesis.reader_demos import DEMONSTRATIONS


@pytest.fixture(scope="module")
def reader():
    return Reader(FrameLexicon(DEMONSTRATIONS))


def tell(reader, lines):
    story, answers = Story(), []
    for line in lines:
        if line.endswith("?"):
            got = reader.ask(line, story)
            answers.append(got["answer"] if got else "NO FRAME")
        else:
            assert reader.read(line, story) is not None, line
    return answers


def test_frames_are_induced_from_demonstrations_and_read_new_names():
    frame = induce_frame("Mary moved to the bathroom.", "move", ["Mary", "bathroom"])
    assert frame.text() == "$1 moved to the $2"
    assert match(frame.pattern, "zoltan moved to the engine room".split()) == [["zoltan"], ["engine", "room"]]
    assert match(frame.pattern, "zoltan flew to the moon".split()) is None
    lex = FrameLexicon([("Who did Mary give the cake to?", ("receiver", "cake", "Mary"))])
    assert lex.parse("Who did Ana give the kite to?")[1] == [["kite"], ["ana"]]
    with pytest.raises(ValueError):
        FrameLexicon([("Mary moved to the bathroom.", ("fly", "Mary", "bathroom"))])


def test_an_unknown_sentence_is_not_guessed(reader):
    story = Story()
    assert reader.read("The moon whispered to the sea.", story) is None
    assert reader.ask("Why is the sky blue?", story) is None
    assert story.events == []


def test_people_objects_and_their_history(reader):
    assert tell(reader, [
        "Mary moved to the bathroom.", "John went to the hallway.", "John picked up the football there.",
        "John went back to the kitchen.", "Afterwards he journeyed to the garden.",
        "Where is the football?", "Where is Mary?", "Where was the football before the garden?",
        "Is John in the hallway?", "How many objects is John carrying?", "What is John carrying?",
        "John dropped the football.", "Mary and Jeff went to the office.", "Then they went to the garden.",
        "What is John carrying?", "Where is Jeff?", "Where is the football?",
    ]) == ["garden", "bathroom", "kitchen", "no", "one", "football", "nothing", "garden", "garden"]


def test_negation_uncertainty_and_explicit_times(reader):
    assert tell(reader, [
        "Sandra is not in the garden.", "Julie is either in the school or the cinema.",
        "Is Sandra in the garden?", "Is Julie in the school?", "Is Julie in the park?",
    ]) == ["no", "maybe", "no"]
    assert tell(reader, [
        "This evening Fred went to the cinema.", "Yesterday Fred went to the park.",
        "This morning Fred went to the school.", "Where was Fred before the cinema?",
        "Where was Fred before the school?",
    ]) == ["school", "park"]


def test_classes_space_size_and_gifts(reader):
    assert tell(reader, [
        "Gertrude is a mouse.", "Mice are afraid of wolves.", "What is Gertrude afraid of?",
        "Lily is a swan.", "Lily is white.", "Greg is a swan.", "What color is Greg?",
    ]) == ["wolf", "white"]
    assert tell(reader, [
        "The kitchen is north of the hallway.", "The den is east of the hallway.",
        "How do you go from the den to the kitchen?", "What is north of the hallway?",
        "The triangle is above the pink rectangle.", "The blue square is to the left of the triangle.",
        "Is the pink rectangle to the right of the blue square?", "Is the pink rectangle above the blue square?",
        "The football fits in the suitcase.", "The suitcase fits in the cupboard.",
        "Does the football fit in the cupboard?", "Does the cupboard fit in the football?",
        "Mary gave the cake to Fred.", "Fred handed the cake to Bill.", "Who gave the cake to Bill?",
        "Who received the cake?", "What did Mary give to Fred?",
    ]) == ["w,n", "kitchen", "yes", "no", "yes", "no", "fred", "bill", "cake"]


@pytest.fixture
def chat(tmp_path):
    agent = Genesis(str(tmp_path / "m.db"))
    yield ChatEngine(agent)
    agent.close()


def test_a_story_told_in_the_chat_is_answered_from_what_was_read(chat):
    cid = chat.new_conversation("en")["id"]
    assert chat.send(cid, "Where is Mary?", "en")["reply"]["meta"]["intent"] != "reader-answer"  # no story yet
    assert chat.send(cid, "Mary moved to the bathroom.", "en")["reply"]["meta"]["intent"] == "reader-read"
    chat.send(cid, "Mary went back to the kitchen.", "en")
    meta = chat.send(cid, "Where is Mary?", "en")["reply"]["meta"]
    assert meta["intent"] == "reader-answer" and meta["answer"] == "kitchen"
    assert babi.answer_from_reply(meta) == "kitchen"
    other = chat.new_conversation("en")["id"]  # stories belong to their conversation
    chat.send(other, "Bob went to the park.", "en")
    assert chat.send(other, "Where is Mary?", "en")["reply"]["meta"]["answer"] is None


def test_premises_and_question_in_one_message_of_prose(chat):
    cid = chat.new_conversation("fr")["id"]
    r = chat.send(cid, "Voici les faits. Sova est un daron. Les darons sont des mirons. Les mirons sont des "
                       "narils. Sova est-il un naril ? Réponds en un mot : oui, non, indéterminé ou "
                       "contradictoire.")["reply"]
    assert r["text"] == "oui" and r["meta"]["intent"] == "discourse"
    other = chat.new_conversation("en")["id"]
    r = chat.send(other, "Mary moved to the bathroom. John went to the hallway. Where is John?", "en")["reply"]
    assert r["meta"]["answer"] == "hallway"
