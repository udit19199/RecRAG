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

This file has 8 items.

=== ITEM id=a8f6c571cc42710f ===
Gold sentences and facts:
Sentence 0: Attabad (), also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan. It is located at 36°19'0N 74°48'0E with an altitude of 2559 metres (8398 feet), and is famous as home of the Attabad Lake.
  Fact 0.0: Attabad, also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan
  Fact 0.1: Attabad is located at 36°19'0N 74°48'0E
  Fact 0.2: Attabad has an altitude of 2559 metres (8398 feet)
  Fact 0.3: Attabad is famous as the home of Attabad Lake
Sentence 1: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 1.0: Abul Kalam Azad expressed concern over the likelihood of violent riots
  Fact 1.1: Mountbatten replied that he would give complete assurance on this question
  Fact 1.2: Mountbatten said there would be no bloodshed and riot
  Fact 1.3: Mountbatten said he is a soldier and not a civilian
  Fact 1.4: Mountbatten said that once partition was accepted in principle, he would issue orders to see there were no communal disturbances anywhere in the country
  Fact 1.5: Mountbatten said that if there were the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud
  Fact 1.6: Jagmohan stated that this and what followed shows the "glaring" "failure of the government machinery"
  Fact 1.7: On 3 June 1947, the partition plan was accepted by the Congress Working Committee
  Fact 1.8: Boloji states that in Punjab there were no riots but there was communal tension
  Fact 1.9: Gandhi was reportedly isolated by Nehru and Patel
  Fact 1.10: Gandhi observed maun vrat (day of silence)
  Fact 1.11: Mountbatten visited Gandhi and said he hoped Gandhi would not oppose the partition
  Fact 1.12: Gandhi wrote the reply: "Have I ever opposed you?"
  Fact 1.13: The border between India and Pakistan (the Radcliffe Line) within British India was determined by a British Government-commissioned report
  Fact 1.14: The Radcliffe Line report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe
  Fact 1.15: Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan
  Fact 1.16: East Pakistan and West Pakistan were separated geographically by India
  Fact 1.17: India was formed out of the majority Hindu regions of British India
  Fact 1.18: Pakistan was formed from the majority Muslim areas of British India
Sentence 2: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 2.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu, which means "a large body of water", covering "river, ocean"
  Fact 2.1: Sindhu was used as the name of the Indus river and also referred to its tributaries
  Fact 2.2: Gavin Flood states that the actual term 'hindu' first occurs as a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu)
  Fact 2.3: The term 'hindu' first occurs in the 6th-century BCE inscription of Darius I
  Fact 2.4: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta
  Fact 2.5: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India
  Fact 2.6: The people of India were referred to as Hinduvān (Hindus) in the 8th century text Chachnama
  Fact 2.7: Hindavī was used as the adjective for Indian in the 8th century text Chachnama
  Fact 2.8: The term 'Hindu' in these ancient records is an ethno-geographical term and did not refer to a religion
  Fact 2.9: The Arabic equivalent Al-Hind likewise referred to the country of India

Retrieved items:
<item 1>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 1>

<item 2>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 2>

<item 3>
Attabad
Attabad (), also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan. It is located at 36°19'0N 74°48'0E with an altitude of 2559 metres
(8398 feet), and is famous as home of the Attabad Lake.
</item 3>

<item 4>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 4>

<item 5>
History of India
Like other settled, agrarian societies in history, those in the Indian subcontinent have been attacked by nomadic tribes throughout its long history. In
evaluating the impact of Islam on the sub-continent, one must note that the northwestern sub-continent was a frequent target of tribes raiding from Central
Asia. In that sense, the Muslim intrusions and later Muslim invasions were not dissimilar to those of the earlier invasions during the 1st millennium. What does
however, make the Muslim intrusions and later Muslim invasions different is that unlike the preceding invaders who assimilated into the prevalent social system,
the successful Muslim conquerors retained their Islamic identity and created new legal and administrative systems that challenged and usually in many cases
superseded the existing systems of social conduct and ethics, even influencing the non-Muslim rivals and common masses to a large extent, though non-Muslim
population was left to their own laws and customs. They also introduced new cultural codes that in some ways were very different from the existing cultural
codes. This led to the rise of a new Indian culture which was mixed in nature, though different from both the ancient Indian culture and later westernized
modern Indian culture.
</item 5>

<item 6>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 6>

<item 7>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 7>

<item 8>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 8>

<item 9>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 9>

<item 10>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 10>

<item 11>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 11>

<item 12>
Muslim world
The term Muslim world, also known as Islamic world and the Ummah (Arabic: أمة‎, meaning "nation" or "community") has different meanings. In a religious sense,
the Islamic Ummah refers to those who adhere to the teachings of Islam, referred to as Muslims. In a cultural sense, the Muslim Ummah refers to Islamic
civilization, exclusive of non-Muslims living in that civilization. In a modern geopolitical sense, the term "Islamic Nation" usually refers collectively to
Muslim-majority countries, states, districts, or towns.
</item 12>

<item 13>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 13>

<item 14>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 14>

<item 15>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 15>

<item 16>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 16>

<item 17>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 17>

<item 18>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 18>

<item 19>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 19>

<item 20>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 20>
=== END ITEM id=a8f6c571cc42710f ===

=== ITEM id=74acf7298f24ee03 ===
Gold sentences and facts:
Sentence 0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 0.0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare.
  Fact 0.1: In the first year (1914) the Socialist Party went mainstream.
  Fact 0.2: In 1914 the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 0.3: The Prohibition Party members were some members of the Suffrage movement.
  Fact 0.4: The Socialist Party was similar to the Progressive Party in the county, as both tried from the outskirts of government to make change.
  Fact 0.5: Socialism failed in its first year.
  Fact 0.6: Socialism still received attention from the press.
  Fact 0.7: The press was aware of the October Revolution (1918) in Russia (now the Soviet Union).
  Fact 0.8: The October Revolution was led by a similarly named government led by Vladimir Lenin.
Sentence 1: Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park. The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to 614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
  Fact 1.0: Much of downtown Portland is relatively flat.
  Fact 1.1: The foothills of the Tualatin Mountains, locally called the 'West Hills', pierce through the northwest and southwest reaches of the city.
  Fact 1.2: Council Crest Park is commonly thought of as the highest point within city limits.
  Fact 1.3: Council Crest Park is in the West Hills.
  Fact 1.4: Council Crest Park rises to an elevation of 1,073 feet (327 m).
  Fact 1.5: The city's actual high point is a little-known and infrequently accessed point at 1,180 feet near Forest Park.
  Fact 1.6: The highest point east of the river is Mt. Tabor.
  Fact 1.7: Mt. Tabor is an extinct volcanic cinder cone.
  Fact 1.8: Mt. Tabor rises to 636 feet (194 m).
  Fact 1.9: Powell Butte rises to 614 feet (187 m).
  Fact 1.10: Rocky Butte rises to 612 feet (187 m).
  Fact 1.11: To the west of the Tualatin Mountains lies the Oregon Coast Range.
  Fact 1.12: To the east lies the actively volcanic Cascade Range.
  Fact 1.13: On clear days, Mt. Hood and Mt. St. Helens dominate the horizon.
  Fact 1.14: On clear days, Mt. Adams and Mt. Rainier can also be seen in the distance.
Sentence 2: Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township. The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of the watershed are impaired due to siltation. The stream has several unnamed tributaries.
  Fact 2.0: Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States.
  Fact 2.1: Frozen Run is approximately long.
  Fact 2.2: Frozen Run flows through Hemlock Township.
  Fact 2.3: The watershed of Frozen Run has an area of an unstated size.
  Fact 2.4: Frozen Run flows through Frosty Valley.
  Fact 2.5: Frozen Run is near a fault.
  Fact 2.6: Frozen Run is designated as a coldwater fishery.
  Fact 2.7: Parts of the Frozen Run watershed are impaired due to siltation.
  Fact 2.8: Frozen Run has several unnamed tributaries.

Retrieved items:
<item 1>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 1>

<item 2>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 2>

<item 3>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 3>

<item 4>
Maine
State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide
'', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital
Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)%
water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.)
</item 4>

<item 5>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 5>

<item 6>
Graph query row:
entity: Columbia County
relationship: LOCATED_IN
detail: None
related: Pennsylvania
</item 6>

<item 7>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 7>

<item 8>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 8>

<item 9>
Knob Mountain (Pennsylvania)
Knob Mountain (also known as Nob Mountain) is a ridge in the northeastern part of Columbia County, Pennsylvania and parts of Luzerne County, Pennsylvania. Its
elevation is over 1720 feet above sea level. Knob Mountain can be seen from a considerable distance, and is also visible from Bloomsburg. The peak of the
mountain is one of the highest points in Columbia County.
</item 9>

<item 10>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 10>
=== END ITEM id=74acf7298f24ee03 ===

=== ITEM id=f0319cf167174955 ===
Gold sentences and facts:
Sentence 0: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 0.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 0.1: Berg lived in Boston before living in Chicago.
  Fact 0.2: Berg studied English at the University of Minnesota.
  Fact 0.3: Berg later ended up with a nursing degree.
  Fact 0.4: Berg's writing career started when she won an essay contest in Parents magazine.
  Fact 0.5: Berg's novels have sold in large numbers since her debut novel in 1993.
  Fact 0.6: Berg's novels have received several awards and nominations since her debut novel in 1993.
  Fact 0.7: Some critics have tagged Berg's novels as sentimental.
  Fact 0.8: Berg won the New England Book Awards in 1997.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km).
  Fact 1.6: The Mississippi River flows to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.7: The Mississippi River has many tributaries.
  Fact 1.8: The Mississippi's watershed drains all or parts of 31 U.S. states.
  Fact 1.9: The Mississippi's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.10: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.11: The Mississippi ranks as the fourth-longest river in the world.
  Fact 1.12: The Mississippi ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.13: The Mississippi River borders or passes through Minnesota.
  Fact 1.14: The Mississippi River borders or passes through Wisconsin.
  Fact 1.15: The Mississippi River borders or passes through Iowa.
  Fact 1.16: The Mississippi River borders or passes through Illinois.
  Fact 1.17: The Mississippi River borders or passes through Missouri.
  Fact 1.18: The Mississippi River borders or passes through Kentucky.
  Fact 1.19: The Mississippi River borders or passes through Tennessee.
  Fact 1.20: The Mississippi River borders or passes through Arkansas.
  Fact 1.21: The Mississippi River borders or passes through Mississippi.
  Fact 1.22: The Mississippi River borders or passes through Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the Mississippi River's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul.
  Fact 2.3: Saint Paul is the state's capital.
  Fact 2.4: Minneapolis is abundantly rich in water.
  Fact 2.5: Minneapolis has 13 lakes.
  Fact 2.6: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.7: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 2.8: Many of Minneapolis's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 2.9: Minneapolis was once the world's flour milling capital.
  Fact 2.10: Minneapolis was once a hub for timber.
  Fact 2.11: Minneapolis and its surrounding region are the primary business center between Chicago and Seattle.
  Fact 2.12: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.13: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.14: Minneapolis is an integral link to the global economy.
  Fact 2.15: Minneapolis is categorized as a global city.
Sentence 3: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 3.0: Newgate School is a post-secondary non-profit vocational-technical school.
  Fact 3.1: Newgate School serves residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 3.2: Newgate provides tuition-free automotive vocational training for low income adults.
  Fact 3.3: Newgate provides technical career placement opportunities for low income adults.
  Fact 3.4: Newgate offers professional automotive technical certification in Auto-body Repair.
  Fact 3.5: Newgate offers professional automotive technical certification in Auto mechanics.
  Fact 3.6: Newgate offers professional automotive technical certification in Detailing.
  Fact 3.7: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 3.8: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings.
  Fact 3.9: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students for whom English is a second language.
  Fact 3.10: In 1981, Newgate pioneered using the sales of car donations as the single funding source for the school.
  Fact 3.11: Newgate's use of car donation sales as its single funding source eliminated dependence on tax-based government funding for support.
  Fact 3.12: Newgate began its Wheels for Women Program in 1996.
  Fact 3.13: Donated cars are repaired by Newgate students.
  Fact 3.14: Donated cars are provided at no cost to single moms.
  Fact 3.15: The single moms are referred by social service agencies like the Jeremiah Program.
  Fact 3.16: The single moms are referred by social service agencies like Lutheran Social Services.
  Fact 3.17: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 3.18: In 2004, Newgate constructed a new modern training facility with bonds financed by the City of Minneapolis.
  Fact 3.19: In 2004, Newgate expanded its Auto Mechanics Training program.

Retrieved items:
<item 1>
Victoria, Texas
Victoria is located 30 miles inland from the Gulf of Mexico. It is a regional hub for a seven - county area known as the ``Golden Crescent '', and serves a
retail trade area of over 250,000 people. Victoria is known as`` The Crossroads'' because of its location within a two - hour drive of Corpus Christi, Houston,
San Antonio, and Austin.
</item 1>

<item 2>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 2>

<item 3>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 3>

<item 4>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 4>

<item 5>
Irish Channel, New Orleans
Irish Channel (French: "Manche irlandaise", Irish: "Cainéal na hÉireann") is a neighborhood of the city of New Orleans. A subdistrict of the Central City/Garden
District Area, its boundaries as defined by the New Orleans City Planning Commission are: Magazine Street to the north, First Street to the east, the
Mississippi River to the south and Toledano Street to the west.
</item 5>

<item 6>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 6>

<item 7>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 7>

<item 8>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 8>

<item 9>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 9>

<item 10>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 10>

<item 11>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 11>

<item 12>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 12>

<item 13>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 13>

<item 14>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 14>

<item 15>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 15>

<item 16>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 16>

<item 17>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 17>

<item 18>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 18>

<item 19>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 19>

<item 20>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 20>
=== END ITEM id=f0319cf167174955 ===

=== ITEM id=2f7fac843afb5eb7 ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 0.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.5: Plague epidemics in London reduced its population by 10 to 30% during those years.
  Fact 0.6: Over 10% of Amsterdam's population died in 1623–25.
  Fact 0.7: Over 10% of Amsterdam's population died in 1635–36.
  Fact 0.8: Over 10% of Amsterdam's population died in 1655.
  Fact 0.9: Over 10% of Amsterdam's population died in 1664.
  Fact 0.10: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.11: The plague of 1576–77 killed 50,000 in Venice.
  Fact 0.12: The plague of 1576–77 in Venice killed almost a third of the population.
  Fact 0.13: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.14: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.15: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.16: Over 60% of Norway's population died in 1348–50.
  Fact 0.17: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been preserved, only fragments of the original score remain.
  Fact 1.0: Scanderbeg (RV 732) is an opera ('dramma per musica') in three acts.
  Fact 1.1: Scanderbeg was composed by Antonio Vivaldi.
  Fact 1.2: Scanderbeg has an Italian libretto by Antonio Salvi.
  Fact 1.3: Scanderbeg was first performed at the Teatro della Pergola in Florence on 22 June 1718.
  Fact 1.4: The first performance of Scanderbeg marked the re-opening of the theatre to public performances.
  Fact 1.5: The libretto of Scanderbeg has been preserved.
  Fact 1.6: Only fragments of the original score of Scanderbeg remain.
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at Teatro San Angelo, Venice in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better-known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 2.5: Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 2.6: The music of Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera a RV number.
  Fact 2.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Scanderbeg (opera)
Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first
performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been
preserved, only fragments of the original score remain.
</item 1>

<item 2>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 2>

<item 3>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 3>

<item 4>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 4>

<item 5>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 5>

<item 6>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 6>

<item 7>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 7>

<item 8>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 8>

<item 9>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 9>

<item 10>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 10>
=== END ITEM id=2f7fac843afb5eb7 ===

=== ITEM id=ea6177c6efaac5b0 ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 0.1: Fort Hill is a National Historic Landmark.
  Fact 0.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.3: The Fort Hill house was the home of John C. Calhoun from 1825 to 1850.
  Fact 0.4: John C. Calhoun was a leading national politician of the period.
  Fact 0.5: The Fort Hill house is significant as the home of John C. Calhoun.
  Fact 0.6: The Fort Hill house is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean had withdrawn from the race two weeks earlier.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed suit a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most popular malls.
  Fact 2.0: North Point Mall is a shopping mall.
  Fact 2.1: North Point Mall is located in Alpharetta, Georgia.
  Fact 2.2: Alpharetta, Georgia is an affluent suburb of Atlanta.
  Fact 2.3: North Point Mall opened on October 20, 1993.
  Fact 2.4: North Point Mall opened as one of the largest shopping malls in the country.
  Fact 2.5: North Point Mall was the second final property built by Homart Development Company.
  Fact 2.6: As of 2018, North Point Mall is one of Atlanta's most popular malls.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: Clemson University is located in Clemson.
  Fact 3.1: University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students.
  Fact 3.3: University of South Carolina has 34,618 students.
  Fact 3.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 3.5: University of South Carolina's school colors are Garnet and Black.
  Fact 3.6: Clemson University's nickname is Tigers.
  Fact 3.7: University of South Carolina's nickname is Gamecocks.
  Fact 3.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 3.9: University of South Carolina's mascot is Cocky.
  Fact 3.10: Clemson University has 5 national championships.
  Fact 3.11: University of South Carolina has 10 national championships.

Retrieved items:
<item 1>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 1>

<item 2>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 2>

<item 3>
North Point Mall
North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest
shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most
popular malls.
</item 3>

<item 4>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 4>

<item 5>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 5>

<item 6>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 6>

<item 7>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 7>

<item 8>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 8>

<item 9>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 9>

<item 10>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 10>
=== END ITEM id=ea6177c6efaac5b0 ===

=== ITEM id=e2aac6d2a80851ef ===
Gold sentences and facts:
Sentence 0: Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example of which is Zewail City of Science and Technology.
  Fact 0.0: Cairo University is ranked 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking).
  Fact 0.1: Cairo University is ranked 551-600 according to QS World University Rankings.
  Fact 0.2: American University in Cairo is ranked 360 according to QS World University Rankings.
  Fact 0.3: Al-Azhar University falls in the 701+ range.
  Fact 0.4: Alexandria University falls in the 701+ range.
  Fact 0.5: Ain Shams University falls in the 701+ range.
  Fact 0.6: Egypt is currently opening new research institutes to modernise research in the nation.
  Fact 0.7: The most recent example of Egypt's new research institutes is Zewail City of Science and Technology.
Sentence 1: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
  Fact 1.0: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School.
  Fact 1.1: Ibrahim Shihata graduated at the top of his class.
  Fact 1.2: Ibrahim Shihata originally planned to continue his education in the United States.
  Fact 1.3: Ibrahim Shihata then received an offer from the Conseil d'Etat to work as a legal advisor in the Ministry of Health.

Retrieved items:
<item 1>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 1>

<item 2>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 2>

<item 3>
Institute of technology
University of Engineering & Technology or University of Engineering Sciences are the recognized universities that grant Bachelor's and master's degrees in
undergraduate and graduate studies respectively. The Bachelor of Science degree awarded by Universities of Engineering & Technology or University of Engineering
Sciences are 4 years full-time program after finishing 13 years of education (international high school certificate) in Pakistan known as F.Sc equivalent to
British system A-Level.
</item 3>

<item 4>
London
A number of world-leading education institutions are based in London. In the 2014/15 QS World University Rankings, Imperial College London is ranked joint 2nd
in the world (alongside The University of Cambridge), University College London (UCL) is ranked 5th, and King's College London (KCL) is ranked 16th. The London
School of Economics has been described as the world's leading social science institution for both teaching and research. The London Business School is
considered one of the world's leading business schools and in 2015 its MBA programme was ranked second best in the world by the Financial Times.
</item 4>

<item 5>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 5>

<item 6>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 6>

<item 7>
Ibrahim Shihata
At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his
education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
</item 7>

<item 8>
Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is
ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings
positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the
UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research,
computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is
also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
</item 8>

<item 9>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 9>

<item 10>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 10>
=== END ITEM id=e2aac6d2a80851ef ===

=== ITEM id=9f29b48beef93955 ===
Gold sentences and facts:
Sentence 0: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 0.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio
  Fact 0.1: WIZE is owned by iHeartMedia, Inc. as part of its Dayton cluster
  Fact 0.2: WIZE's main format is classic country targeted toward Springfield
  Fact 0.3: WIZE's transmitter is located in Springfield
  Fact 0.4: WIZE's former studios are located in Springfield
Sentence 1: Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250 housing units.
  Fact 1.0: Jackson Township is one of eleven townships in Randolph County, Indiana, United States
  Fact 1.1: As of the 2010 census, Jackson Township's population was 619
  Fact 1.2: Jackson Township contained 250 housing units
Sentence 2: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 2.0: The county motto is "Where Illinois Began"
  Fact 2.1: The motto reflects the county's important role in the state's history
  Fact 2.2: The county contains the historically important village of Kaskaskia
  Fact 2.3: Kaskaskia was Illinois's first capital
Sentence 3: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 3.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina
  Fact 3.1: The land Springfield occupies was originally settled by trappers and traders who came to the Sangamon River in 1818
  Fact 3.2: The settlement's first cabin was built in 1820 by John Kelly
  Fact 3.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street
  Fact 3.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities
  Fact 3.5: Settlers came to the city from Kentucky, Virginia, and as far as North Carolina
  Fact 3.6: By 1832, Senator Calhoun had fallen out of favor with the public
  Fact 3.7: In 1832, the town renamed itself Springfield after Springfield, Massachusetts
  Fact 3.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley
  Fact 3.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory
  Fact 3.10: Springfield, Massachusetts had built itself from a frontier outpost to national power through ingenuity
  Fact 3.11: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts
  Fact 3.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809
  Fact 3.13: Kaskaskia remained the capital through statehood in 1818 and through the first year as a state in 1819
  Fact 3.14: Vandalia was the second state capital of Illinois from 1819 to 1839
  Fact 3.15: Springfield became the third and current capital of Illinois in 1839
  Fact 3.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates
  Fact 3.17: Lincoln and his associates were nicknamed the "Long Nine"
  Fact 3.18: The Long Nine had a combined height of 54 feet (16 m)

Retrieved items:
<item 1>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 1>

<item 2>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 2>

<item 3>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 3>

<item 4>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 4>

<item 5>
Mississippi
Mississippi ( (listen)) is a state located in the southeastern region of the United States. Mississippi is the 32nd largest and 34th-most populous of the 50
United States. Mississippi is bordered to north by Tennessee, to the east by Alabama, to the south by the Gulf of Mexico, to the southwest by Louisiana, and to
the northwest by Arkansas.  Mississippi's western boundary is largely defined by the Mississippi River.  Jackson is both the state's capital and largest city.
Greater Jackson, with an estimated population of 580,166 in 2018, is the most populous metropolitan area in Mississippi and the 95th-most populous in the United
States.
</item 5>

<item 6>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 6>

<item 7>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 7>

<item 8>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 8>

<item 9>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 9>

<item 10>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 10>

<item 11>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 11>

<item 12>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 12>

<item 13>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 13>

<item 14>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 14>

<item 15>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 15>

<item 16>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 16>

<item 17>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 17>

<item 18>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 18>

<item 19>
Jackie Jackson (album)
Jackie Jackson is the self-titled debut album from Jackie Jackson, the eldest member of The Jackson 5, released on Motown Records. It was arranged by Eddy
Manson, Gene Page and The Corporation.
</item 19>

<item 20>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 20>
=== END ITEM id=9f29b48beef93955 ===

=== ITEM id=b93318e8a7b12c82 ===
Gold sentences and facts:
Sentence 0: Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was 1,890 at the 2010 census, up from 1,372 at the 2000 census.
  Fact 0.0: Los Alamos means "The Cottonwoods" in Spanish
  Fact 0.1: Los Alamos is a census-designated place (CDP)
  Fact 0.2: Los Alamos is in Santa Barbara County, California, United States
  Fact 0.3: Los Alamos is located in the Los Alamos Valley
  Fact 0.4: The town of Los Alamos is usually considered part of the Santa Ynez Valley community
  Fact 0.5: Los Alamos is connected to the cities Vandenberg AFB, Lompoc, Buellton, and Solvang
  Fact 0.6: Los Alamos is connected to other Santa Barbara County cities
  Fact 0.7: Los Alamos is northwest of Los Angeles
  Fact 0.8: Los Alamos is south of San Francisco
  Fact 0.9: The population of Los Alamos was 1,890 at the 2010 census
  Fact 0.10: The population of Los Alamos increased from 1,372 at the 2000 census
Sentence 1: KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and the transmitter tower is located west of Los Alamos, New Mexico.
  Fact 1.0: KABG broadcasts at 98.5 MHz
  Fact 1.1: KABG is an American radio station
  Fact 1.2: KABG is licensed to Los Alamos, New Mexico
  Fact 1.3: KABG serves the Santa Fe and Albuquerque radio markets
  Fact 1.4: KABG is owned by American General Media
  Fact 1.5: KABG has a classic hits format
  Fact 1.6: KABG plays top 40 hits mostly from the 1970s to the early 1990s
  Fact 1.7: KABG's studios are located in Northeast Albuquerque
  Fact 1.8: KABG's transmitter tower is located west of Los Alamos, New Mexico

Retrieved items:
<item 1>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 1>

<item 2>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 2>

<item 3>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 3>

<item 4>
Almond Township, Big Stone County, Minnesota
Almond Township is a township in Big Stone County, Minnesota, United States. The population was 190 as of the 2000 census. Almond Township was organized in
1880.
</item 4>

<item 5>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 5>

<item 6>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 6>

<item 7>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 7>

<item 8>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 8>

<item 9>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 9>

<item 10>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 10>
=== END ITEM id=b93318e8a7b12c82 ===
