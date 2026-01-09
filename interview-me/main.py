#!/usr/bin/env python

import openai
import json


class Attribute:
    def __init__(self, keyword, value):
        self.keyword = keyword
        self.value = value


class Entity:
    def __init__(self, keywords, attributes):
        self.keywords = keywords
        self.attributes = attributes

    def missing_info(self):
        return [k for k in self.keywords if k not in self.attributes]


class Person(Entity):
    keywords = ["birth year", "name", "gender", "alias"]

    def __init__(self, alias):
        super().__init__(Person.keywords, {})
        self.alias = alias


class PersonPlaceLink(Entity):
    keywords = ["event", "birth place"]

    def __init__(self):
        super().__init__(PersonPlaceLink.keywords, {})


class Place(Entity):
    keywords = ["address"]

    def __init__(self, alias):
        self.alias = alias
        super().__init__(Place.keywords, {})


class Event(Entity):
    keywords = ["name", "organiser name", "alias"]

    def __init__(self):
        super().__init__(Event.keywords, {})


class EventPlaceLink(Entity):
    keywords = ["year"]

    def __init__(self):
        super().__init__(EventPlaceLink.keywords, {})


def main():
    # Map from persons to their aliases used in the conversation.
    persons = {}
    events = {}
    places = {}
    # The key "interview-me-20230910" was created by openai account i@hz.gl.
    openai.organization = ""
    openai.api_key = ""
    # print(openai.Model.list())
    # https://platform.openai.com/docs/api-reference/chat/create
    messages = [
        {
            "role": "system",
            "content": """
You are a proficient AI with a specialty in distilling informationm, based on the following text, identify and list the persons and place names that were mentioned or discussed.
Tell me the facts listed, extract persons, place names, dates from them.
Produce the output in JSON.
""",
        },
        {"role": "user", "content": "Good evening"},
        {
            "role": "user",
            "content": "",
        },
    ]
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages,
        temperature=0,
    )
    print(response)

    resp = json.loads(response["choices"][0]["message"]["content"])
    print(resp)
    for alias in resp["Persons"]:
        if not alias in persons:
            persons[alias] = Person(alias)
    for alias in resp["Place Names"]:
        if not alias in places:
            places[alias] = Place(alias)

    # Missing topics of interest: description of the colleague (name, gender, role), story of the place.
    messages.append(
        {
            "role": "system",
            "content": f"ask the user to describe the {resp['Persons'][0]}",
        }
    )
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages,
        temperature=0,
    )
    print(response)

    messages.append(
        {
            "role": "system",
            "content": """
You are a proficient AI with a specialty in distilling informationm, identify and list the persons, events, places, companies that were discussed.
""",
        }
    )

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages,
        temperature=0,
    )
    print(response)


if __name__ == "__main__":
    main()
