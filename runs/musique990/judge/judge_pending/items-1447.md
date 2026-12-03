Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=27467114c81f2328 ===
Gold sentences and facts:
Sentence 0: Nada () is a town in Danzhou city, Hainan province, China. Nada was established more than 400 years ago, and has been the administrative seat and urban center of Danzhou (formerly Dan County) since 1958. It has a population of 220,000 as of 2010.
  Fact 0.0: Nada is a town in Danzhou city, Hainan province, China.
  Fact 0.1: Nada was established more than 400 years ago.
  Fact 0.2: Nada has been the administrative seat of Danzhou since 1958.
  Fact 0.3: Nada has been the urban center of Danzhou since 1958.
  Fact 0.4: Danzhou was formerly Dan County.
  Fact 0.5: Nada has a population of 220,000 as of 2010.
Sentence 1: The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a potentially volatile situation between militarily strong regional states.
  Fact 1.0: The EP-3 was operating away from the PRC island province of Hainan.
  Fact 1.1: The EP-3 was operating away from the Chinese military installation in the Paracel Islands.
  Fact 1.2: The EP-3 was intercepted by two J-8 fighters.
  Fact 1.3: A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot.
  Fact 1.4: The EP-3 was forced to make an emergency landing on Hainan.
  Fact 1.5: The 24 EP-3 crew members were detained and interrogated by Chinese authorities until a statement was delivered by the United States government regarding the incident.
  Fact 1.6: The exact phrasing of the United States government's statement was intentionally ambiguous.
  Fact 1.7: The statement allowed both countries to save face.
  Fact 1.8: The statement defused a potentially volatile situation between militarily strong regional states.

Retrieved items:
<item 1>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 1>

<item 2>
Norfolk Island
nf
</item 2>

<item 3>
51st state
Other less likely contenders are Guam and the United States Virgin Islands, both of which are unincorporated organized territories of the United States. Also,
the Northern Mariana Islands and American Samoa, an unorganized, unincorporated territory, could both attempt to gain statehood. Some proposals call for the
Virgin Islands to be admitted with Puerto Rico as one state (often known as the proposed "Commonwealth of Prusvi", for Puerto Rico/U.S. Virgin Islands, or as
"Puerto Virgo"), and for the amalgamation of U.S. territories or former territories in the Pacific Ocean, in the manner of the "Greater Hawaii" concept of the
1960s. Guam and the Northern Mariana Islands would be admitted as one state, along with Palau, the Federated States of Micronesia, and the Marshall Islands
(although these latter three entities are now separate sovereign nations, which have Compact of Free Association relationships with the United States).
</item 3>

<item 4>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 4>

<item 5>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 5>

<item 6>
Hainan Island incident
The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it
was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an
emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States
government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a
potentially volatile situation between militarily strong regional states.
</item 6>

<item 7>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 7>

<item 8>
South Cotabato
General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province
of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
</item 8>

<item 9>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 9>

<item 10>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 10>

<item 11>
Iceberg Peak
Iceberg Peak is a mountain located on Vancouver Island, British Columbia, Canada. Within the boundaries of Strathcona Provincial Park, this peak lies at the
south end of Rees Ridge. Mount Celeste lies at the north end of this ridge.
</item 11>

<item 12>
Australia
Each state and major mainland territory has its own parliament — unicameral in the Northern Territory, the ACT and Queensland, and bicameral in the other
states. The states are sovereign entities, although subject to certain powers of the Commonwealth as defined by the Constitution. The lower houses are known as
the Legislative Assembly (the House of Assembly in South Australia and Tasmania); the upper houses are known as the Legislative Council. The head of the
government in each state is the Premier and in each territory the Chief Minister. The Queen is represented in each state by a governor; and in the Northern
Territory, the Administrator. In the Commonwealth, the Queen's representative is the Governor-General.The Commonwealth Parliament also directly administers the
following external territories: Ashmore and Cartier Islands; Australian Antarctic Territory; Christmas Island; Cocos (Keeling) Islands; Coral Sea Islands; Heard
Island and McDonald Islands; and Jervis Bay Territory, a naval base and sea port for the national capital in land that was formerly part of New South Wales. The
external territory of Norfolk Island previously exercised considerable autonomy under the Norfolk Island Act 1979 through its own legislative assembly and an
Administrator to represent the Queen.
</item 12>

<item 13>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 13>

<item 14>
Ap Lo Chun
Ap Lo Chun () is a small island in the New Territories of Hong Kong. It is located in Ap Chau Bay () between Ap Chau in the east and Sai Ap Chau in the west,
with the islet of Ap Tan Pai nearby in the northeast. It is under the administration of North District.
</item 14>

<item 15>
Comox Valley
The Comox Valley is a region on the east coast of Vancouver Island, British Columbia, Canada, that includes the city of Courtenay, the town of Comox, the
village of Cumberland, and the unincorporated settlements of Royston, Union Bay, Fanny Bay, Black Creek and Merville. The communities of Denman Island and
Hornby Island are also considered part of the Comox Valley. The Comox Valley contains the 61st largest metropolitan area in Canada with a population of about
54,000.
</item 15>

<item 16>
Port Blair
Port Blair (pronunciation (help info)) is the capital of the Andaman and Nicobar Islands, a union territory of India situated in the Bay of Bengal. It is also
the local administrative sub-division (tehsil) of the islands, the headquarters for the district of South Andaman, and is the territory's only notified town. It
houses the headquarters of the Andaman and Nicobar Police and the Andaman and Nicobar Command, the first integrated tri-command of the armed forces of India.
</item 16>

<item 17>
Jakarta
Jakarta is officially a province with special capital region status, yet is commonly referred to as a city. The Jakarta provincial government administers five
administrative cities and one administrative regency.
</item 17>

<item 18>
Saint Barthélemy
Saint Barthélemy was for many years a French commune forming part of Guadeloupe, which is an overseas region and department of France. Through a referendum in
2003, island residents sought separation from the administrative jurisdiction of Guadeloupe, and it was finally accomplished in 2007. The island of Saint
Barthélemy became an Overseas Collectivity (COM). A governing territorial council was elected for its administration, which has provided the island with a
certain degree of autonomy. The Hotel de Ville, which was the town hall, is now the Hotel de la Collectivité. A senator represents the island in Paris. St.
Barthélemy has retained its free port status.
</item 18>

<item 19>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 19>

<item 20>
Australia
In 2015, the Commonwealth Parliament abolished self-government, integrating Norfolk Island into the Australian tax and welfare systems and replacing its
legislative assembly with a council. Macquarie Island is administered by Tasmania, and Lord Howe Island by New South Wales.
</item 20>
=== END ITEM id=27467114c81f2328 ===
