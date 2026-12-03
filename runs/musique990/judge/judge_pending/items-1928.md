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

This file has 4 items.

=== ITEM id=9592533403ee5a82 ===
Gold sentences and facts:
Sentence 0: Masherbrum (Urdu: ما شربرم ‎; formerly known as K1) is located in the Ghanche District, Gilgit Baltistan of Pakistan. At 7,821 metres (25,659 ft) it is the 22nd highest mountain in the world and the 9th highest in Pakistan. It was the first mapped peak in the Karakoram mountain range, hence the designation "K1".
  Fact 0.0: Masherbrum (Urdu) is formerly known as K1.
  Fact 0.1: Masherbrum is located in the Ghanche District, Gilgit Baltistan of Pakistan.
  Fact 0.2: Masherbrum is 7,821 metres (25,659 ft) high.
  Fact 0.3: Masherbrum is the 22nd highest mountain in the world.
  Fact 0.4: Masherbrum is the 9th highest mountain in Pakistan.
  Fact 0.5: Masherbrum was the first mapped peak in the Karakoram mountain range.
  Fact 0.6: Masherbrum is designated 'K1' because it was the first mapped peak in the Karakoram.
Sentence 1: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 1.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 1.1: Mountbatten replied to Azad: 'At least on this question I shall give you complete assurance.'
  Fact 1.2: Mountbatten said: 'I shall see to it that there is no bloodshed and riot.'
  Fact 1.3: Mountbatten said: 'I am a soldier and not a civilian.'
  Fact 1.4: Mountbatten said: 'Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country.'
  Fact 1.5: Mountbatten said: 'If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud.'
  Fact 1.6: Jagmohan has stated that this and what followed shows the 'glaring' 'failure of the government machinery'.
  Fact 1.7: On 3 June 1947, the partition plan was accepted by the Congress Working Committee.
  Fact 1.8: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 1.9: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 1.10: Gandhi observed maun vrat (day of silence).
  Fact 1.11: Mountbatten visited Gandhi and said he hoped that Gandhi would not oppose the partition.
  Fact 1.12: Gandhi wrote the reply: 'Have I ever opposed you?'
  Fact 1.13: Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report.
  Fact 1.14: The Radcliffe Line report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe.
  Fact 1.15: Pakistan came into being with two non-contiguous enclaves: East Pakistan (today Bangladesh) and West Pakistan.
  Fact 1.16: East Pakistan and West Pakistan were separated geographically by India.
  Fact 1.17: India was formed out of the majority Hindu regions of British India.
  Fact 1.18: Pakistan was formed from the majority Muslim areas of British India.
Sentence 2: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 2.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu.
  Fact 2.1: Sindhu means 'a large body of water', covering 'river, ocean'.
  Fact 2.2: The word Sindhu was used as the name of the Indus river.
  Fact 2.3: The word Sindhu also referred to the tributaries of the Indus river.
  Fact 2.4: Gavin Flood states that the actual term 'hindu' first occurs as a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu).
  Fact 2.5: The term 'hindu' first occurs more specifically in the 6th-century BCE inscription of Darius I.
  Fact 2.6: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta.
  Fact 2.7: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India.
  Fact 2.8: The people of India were referred to as Hinduvan (Hindus) in the 8th century text Chachnama.
  Fact 2.9: Hindavi was used as the adjective for Indian in the 8th century text Chachnama.
  Fact 2.10: The term 'Hindu' in these ancient records is an ethno-geographical term.
  Fact 2.11: The term 'Hindu' in these ancient records did not refer to a religion.
  Fact 2.12: The Arabic equivalent Al-Hind likewise referred to the country of India.

Retrieved items:
<item 1>
Southeast Asia
Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire
population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around
the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East
Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of
Portuguese rule.
</item 1>

<item 2>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 2>

<item 3>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 3>

<item 4>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 4>

<item 5>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 5>

<item 6>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 6>

<item 7>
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
</item 7>

<item 8>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 8>

<item 9>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 9>

<item 10>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 10>

<item 11>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 11>

<item 12>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 12>

<item 13>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 13>

<item 14>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 14>

<item 15>
Masherbrum
Masherbrum (Urdu: ما شربرم ‎; formerly known as K1) is located in the Ghanche District, Gilgit Baltistan of Pakistan. At 7,821 metres (25,659 ft) it is the 22nd
highest mountain in the world and the 9th highest in Pakistan. It was the first mapped peak in the Karakoram mountain range, hence the designation "K1".
</item 15>

<item 16>
Muslim world
The term Muslim world, also known as Islamic world and the Ummah (Arabic: أمة‎, meaning "nation" or "community") has different meanings. In a religious sense,
the Islamic Ummah refers to those who adhere to the teachings of Islam, referred to as Muslims. In a cultural sense, the Muslim Ummah refers to Islamic
civilization, exclusive of non-Muslims living in that civilization. In a modern geopolitical sense, the term "Islamic Nation" usually refers collectively to
Muslim-majority countries, states, districts, or towns.
</item 16>

<item 17>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 17>

<item 18>
Islam by country
About 15% of Muslims reside in Sub-Saharan Africa, and sizeable Muslim communities are also found in the Americas, China, Russia, and Europe.Western Europe
hosts many Muslim immigrant communities where Islam is the second-largest religion after Christianity, where it represents 6% of the total population or 24
million people. Converts and immigrant communities are found in almost every part of the world.
</item 18>

<item 19>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 19>

<item 20>
History of India
Muslim rule started in parts of north India in the 13th century when the Delhi Sultanate was founded in 1206 CE by the Central Asian Turks. The Delhi Sultanate
ruled the major part of northern India in the early 14th century, but declined in the late 14th century when several powerful Hindu states such as the
Vijayanagara Empire, Gajapati Kingdom, Ahom Kingdom, as well as Rajput dynasties and states, such as Mewar dynasty, emerged. The 15th century saw the emergence
of Sikhism. In the 16th century, Mughals came from Central Asia and gradually covered most of India. The Mughal Empire suffered a gradual decline in the early
18th century, which provided opportunities for the Maratha Empire, Sikh Empire and Mysore Kingdom to exercise control over large areas of the subcontinent.
</item 20>
=== END ITEM id=9592533403ee5a82 ===

=== ITEM id=9e5c119c10183d37 ===
Gold sentences and facts:
Sentence 0: Alaska regularly supports Republicans in presidential elections and has done so since statehood. Republicans have won the state's electoral college votes in all but one election that it has participated in (1964). No state has voted for a Democratic presidential candidate fewer times. Alaska was carried by Democratic nominee Lyndon B. Johnson during his landslide election in 1964, while the 1960 and 1968 elections were close. Since 1972, however, Republicans have carried the state by large margins. In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%. McCain's running mate was Sarah Palin, the state's governor and the first Alaskan on a major party ticket. Obama lost Alaska again in 2012, but he captured 40% of the state's vote in that election, making him the first Democrat to do so since 1968.
  Fact 0.0: Alaska regularly supports Republicans in presidential elections and has done so since statehood.
  Fact 0.1: Republicans have won Alaska's electoral college votes in all but one election that Alaska has participated in.
  Fact 0.2: The one election Republicans did not win Alaska's electoral college votes was 1964.
  Fact 0.3: No state has voted for a Democratic presidential candidate fewer times than Alaska.
  Fact 0.4: Alaska was carried by Democratic nominee Lyndon B. Johnson during his landslide election in 1964.
  Fact 0.5: The 1960 and 1968 elections were close in Alaska.
  Fact 0.6: Since 1972, Republicans have carried Alaska by large margins.
  Fact 0.7: In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%.
  Fact 0.8: McCain's running mate was Sarah Palin.
  Fact 0.9: Sarah Palin was the state's governor.
  Fact 0.10: Sarah Palin was the first Alaskan on a major party ticket.
  Fact 0.11: Obama lost Alaska again in 2012.
  Fact 0.12: Obama captured 40% of Alaska's vote in 2012.
  Fact 0.13: Obama was the first Democrat to capture 40% of Alaska's vote since 1968.
Sentence 1: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 1.0: The Republicans regained the majority of the Senate in the 114th Congress.
  Fact 1.1: The 114th Congress started in January 2015.
  Fact 1.2: The Republicans had not controlled the Senate since January 2007.
  Fact 1.3: The Republicans needed a net gain of at least six seats to obtain a Senate majority.
  Fact 1.4: The Republicans held all of their seats.
  Fact 1.5: The Republicans gained nine Democratic-held seats.
  Fact 1.6: The Republicans defeated five Democratic incumbents.
Sentence 2: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 2.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure.
  Fact 2.1: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 2.2: Article One, Section 5 of the United States Constitution states: "Each House may determine the rules of its proceedings... "

Retrieved items:
<item 1>
2018 Alaska gubernatorial election
The 2018 Alaska gubernatorial election will take place on November 6, 2018, to elect the Governor and Lieutenant Governor of Alaska. Incumbent Governor Bill
Walker is running for re-election to a second term again as an Independent candidate. In the primaries for recognized political parties, candidates for Governor
and Lieutenant Governor run separately. The winners of each respective primary for Governor and Lieutenant Governor then become a joint ticket in the general
election for their political party.
</item 1>

<item 2>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 2>

<item 3>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 3>

<item 4>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 4>

<item 5>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 5>

<item 6>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 6>

<item 7>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 7>

<item 8>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 8>

<item 9>
Alaska
Alaska regularly supports Republicans in presidential elections and has done so since statehood. Republicans have won the state's electoral college votes in all
but one election that it has participated in (1964). No state has voted for a Democratic presidential candidate fewer times. Alaska was carried by Democratic
nominee Lyndon B. Johnson during his landslide election in 1964, while the 1960 and 1968 elections were close. Since 1972, however, Republicans have carried the
state by large margins. In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%. McCain's running mate was Sarah Palin, the
state's governor and the first Alaskan on a major party ticket. Obama lost Alaska again in 2012, but he captured 40% of the state's vote in that election,
making him the first Democrat to do so since 1968.
</item 9>

<item 10>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 10>
=== END ITEM id=9e5c119c10183d37 ===

=== ITEM id=0a828f8c000ae1b2 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 0.0: The season table lists seasons with episode counts, first aired dates, and last aired dates.
  Fact 0.1: One season had 20 episodes, first aired February 21, 2003, and last aired September 26, 2003.
  Fact 0.2: One season had 23 episodes, first aired January 16, 2004, and last aired November 5, 2004.
  Fact 0.3: One season had 23 episodes, first aired February 18, 2005, and last aired November 4, 2005.
  Fact 0.4: One season had 24 episodes, first aired February 17, 2006, and last aired November 17, 2006.
  Fact 0.5: One season had 24 episodes, first aired February 16, 2007, and last aired November 2, 2007.
  Fact 0.6: One season had 27 episodes, first aired January 11, 2008, and last aired November 14, 2008.
  Fact 0.7: One season had 31 episodes, first aired February 20, 2009, and last aired October 16, 2009.
  Fact 0.8: One season had 25 episodes, first aired February 19, 2010, and last aired November 12, 2010.
  Fact 0.9: One season had 35 episodes, first aired January 14, 2011, and last aired November 11, 2011.
  Fact 0.10: One season had 35 episodes, first aired January 13, 2012, and last aired November 16, 2012.
  Fact 0.11: One season had 35 episodes, first aired January 18, 2013, and last aired November 22, 2013.
  Fact 0.12: One season had 35 episodes, first aired January 17, 2014, and last aired November 21, 2014.
  Fact 0.13: One season had 35 episodes, first aired January 9, 2015, and last aired November 20, 2015.
  Fact 0.14: One season had 38 episodes, first aired January 15, 2016, and last aired November 11, 2016.
  Fact 0.15: One season had 35 episodes, first aired January 20, 2017, and last aired November 17, 2017.
  Fact 0.16: One season had TBA episodes, first aired January 19, 2018, with its last airing to be announced (TBA).
Sentence 1: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
  Fact 1.0: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher.
  Fact 1.1: The New New Rules is the sequel to Bill Maher's 2005 book.
  Fact 1.2: The New New Rules was published in late 2011.
  Fact 1.3: The New New Rules was published by Blue Rider Press.
  Fact 1.4: Blue Rider Press is an imprint of Penguin Books.

Retrieved items:
<item 1>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 1>

<item 2>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 2>

<item 3>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 3>

<item 4>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 4>

<item 5>
The Real World: Cancun
The Real World: Cancun is the twenty-second season of MTV's reality television series "The Real World", which focuses on a group of diverse strangers living
together for several months in a different city each season, as cameras follow their lives and interpersonal relationships. It is the only season of "The Real
World" to be filmed in Mexico.
</item 5>

<item 6>
The Swift Show
The Swift Show is an American variety/game show that aired on Thursdays at 8:30pm EST on NBC premiering April 1, 1948 and running to 1949.
</item 6>

<item 7>
Normal (New Girl)
Fox subsequently released a set of official rules for the game, which can be summarized ``There are no real rules ''. The characters also played True American
in`` Cooler'', the 15th episode of the second season, in ``Mars Landing '', the 20th episode of the third season and in`` Wedding Eve'' the 21st episode of the
fifth season.
</item 7>

<item 8>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 8>

<item 9>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 9>

<item 10>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 10>

<item 11>
Basketball Wives LA
The sixth season of ``Basketball Wives LA ''was confirmed by VH1 with a premiere date of April 17, 2017. Filming started in October 2016 and Evelyn Lozada a
former cast member of Basketball Wives has confirmed her return on social media and via The Real where she severed as a guest host for a week. Jennifer Williams
also a former cast member of Basketball Wives has been spotted filming with cast member Tami Roman. Also this season four newbies Aja Metoyer, Keonna Green,
Bonnie - Jill Laflil, and Evelyn Lozada taking on the main cast replacing departing cast members Angel Brinks, LaTosha Duffey, Angel Love.
</item 11>

<item 12>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 12>

<item 13>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 13>

<item 14>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 14>

<item 15>
The New Day (professional wrestling)
The stable originally debuted on the July 21, 2014 episode of Raw, but made their official television debut as The New Day in November 2014. On April 2015 at
Extreme Rules, they won their first WWE Tag Team Championship. They lost the championship to The Prime Time Players the following month at Money in the Bank,
but won it back in August at SummerSlam; their second reign became the longest in the title's history, the first to last more than a year, and the last with the
title being the sole tag team championship in WWE. On December 14, 2016, they became the longest reigning tag team champions in WWE history (beating
Demolition's 28 - year - old record of 478 days with WWE's original World Tag Team Championship) and the longest reigning champions for any WWE championship
over the last two decades; they lost the renamed Raw Tag Team Championship four days later to Cesaro and Sheamus. After being drafted to SmackDown in April
2017, they went on to capture the SmackDown Tag Team Championship on two separate occasions.
</item 15>

<item 16>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 16>

<item 17>
Normal (New Girl)
After ``Normal ''aired, internet sources began to summarize the rules for True American, which the characters described as a mix of a drinking game and Candy
Land where the floor is lava; it also involves shouting the names of American presidents. The idea of True American came from a New Girl writer who played a
similar game in college. As she could not remember the game's exact rules, the writers focused on making the game as funny on the page as possible, but only
established chanting`` JFK! FDR!'' and walking on chairs. As the cast did not understand the game during shooting, the writers created more rules on the spot,
advised the actors to ``have fun, dig in, jump in ''and play it as if`` they'd been playing this thing for years and years and years.'' The high - energy feel
of the game and the amounts of coverage made filming True American more challenging for the actors than normal episodes. Producers Dave Finkel, Brett Baer, and
writer Luvh Rakhe, came up with most of the obscure American history facts, but much was cut from the finished episode.
</item 17>

<item 18>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 18>

<item 19>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 19>

<item 20>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 20>

<item 21>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 21>

<item 22>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 22>

<item 23>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 23>

<item 24>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 24>

<item 25>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 25>

<item 26>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 26>

<item 27>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 27>

<item 28>
Big Brother Naija (season 3)
Big Brother Naija 2018, also known as Big Brother Naija: Double Wahala is the third season of the Nigerian version of the reality show Big Brother. It was
launched on 28 January 2018 on DStv channel 198. Ex-housemate Ebuka Obi - Uchendu from season one as the host.
</item 28>

<item 29>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 29>

<item 30>
Life of Ryan
Life of Ryan is an American reality television series on MTV. The series debuted on August 27, 2007 with the second season premiering on January 8, 2008. The
series follows the day-to-day life of professional skateboarder Ryan Sheckler as he manages his personal life and his career. Most episodes take place at
Sheckler's home in San Clemente, California. His friends, along with fellow professional skateboarders, make various appearances in the series. The show aired
for 3 seasons total.
</item 30>

<item 31>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 31>

<item 32>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 32>

<item 33>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 33>

<item 34>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 34>

<item 35>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 35>

<item 36>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 36>

<item 37>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 37>

<item 38>
America's Funniest Home Videos
In May 2017, ABC renewed AFV for a 28th season. For the start of the season on October 8, 2017 instead of leading off Sunday nights, it aired Sunday nights at 8
p.m. ET / 7 p.m. CT and was lead into at the start of the season by The Toy Box. During some parts of the holiday season starting on November 26, 2017 and
remaining that way for almost the first two months of 2018 through January 21, 2018 (and final 'repeat / repeat' on February 4, 2018), AFV aired in a 'repeat /
new episode' scheduling format. AFV returned with new episodes in the 7 / 6 central timeslot (still an hour - long on Sunday nights) due to holiday movie
presentations and specials airing on ABC on Sunday nights at 8 / 7 central during the holiday season on December 10, 2017 and then permanently starting on
February 11, 2018. ABC renewed AFV for a 29th season on March 13, 2018.
</item 38>

<item 39>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 39>

<item 40>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 40>

<item 41>
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 41>

<item 42>
Chasing News
Chasing News with Bill Spadea (formerly Chasing New Jersey and Chasing News) is a news and talk show program broadcast by WWOR-TV, a MyNetworkTV O&O based in
Secaucus, New Jersey and serving New York City, and sister to Fox flagship station WNYW-TV. The program airs nightly at 11 PM on WWOR and is rerun on WNYW and
its sister station, WTXF-TV.
</item 42>

<item 43>
Meet the Press
The program has been hosted by 12 different moderators to date, beginning with creator Martha Rountree. The show's moderator since 2014 is Chuck Todd, who also
serves as political director for NBC News.
</item 43>

<item 44>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 44>

<item 45>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 45>

<item 46>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 46>

<item 47>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 47>

<item 48>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 48>
=== END ITEM id=0a828f8c000ae1b2 ===

=== ITEM id=619f6d000dc0cf00 ===
Gold sentences and facts:
Sentence 0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs as the youngest team in the NBA with the 28th highest total salary in the league. The team became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played. The Thunder were then eliminated by the eventual NBA champions, the Los Angeles Lakers in six games in the First Round. The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
  Fact 0.0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs.
  Fact 0.1: The Thunder made the playoffs as the youngest team in the NBA.
  Fact 0.2: The Thunder made the playoffs with the 28th highest total salary in the league.
  Fact 0.3: The Thunder became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played.
  Fact 0.4: The Thunder were eliminated by the eventual NBA champions, the Los Angeles Lakers, in six games in the First Round.
  Fact 0.5: The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
Sentence 1: Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 -- 62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
  Fact 1.0: Wilt Chamberlain holds the all-time record for total points scored in a season (4,029).
  Fact 1.1: Wilt Chamberlain holds the all-time record for points per game in a season (50.4).
  Fact 1.2: Both of Wilt Chamberlain's all-time season records were achieved in the 1961-62 season.
  Fact 1.3: Wilt Chamberlain holds the rookie record for points per game, averaging 37.6 points in the 1959-60 season.
  Fact 1.4: Among active players, Kevin Durant has the highest point total in a season (2,593).
  Fact 1.5: Among active players, Kevin Durant has the highest scoring average in a season (32.0).
  Fact 1.6: Both of Kevin Durant's season records were achieved in the 2013-14 season.

Retrieved items:
<item 1>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 1>

<item 2>
List of highest-scoring NBA games
The highest - scoring regular season game is the triple - overtime game between the Detroit Pistons and the Denver Nuggets on December 13, 1983. The two teams
combined to score 370 points, with the Pistons defeating the Nuggets 186 -- 184. An NBA - record four players scored over 40 points in the game, including the
Nuggets' Kiki Vandeweghe with a game - high 51. The two teams also set several other NBA records, including the most points scored by one team (186 points), the
most points scored by a losing team (184), the most field goals by two teams (142), most field goals by one team (74) and most assists by two teams (93).
</item 2>

<item 3>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 3>

<item 4>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 4>

<item 5>
Kobe Bryant
With career averages of 25.0 points, 5.2 rebounds, 4.7 assists, and 1.4 steals per game, he is considered one of the most complete players in NBA history. He
was the first player in NBA history to have at least 30,000 career points and 6,000 career assists, and is one of only four players with 25,000 points, 6,000
rebounds and 6,000 assists. Bryant led the NBA in scoring during the 2005 -- 06 and 2006 -- 07 seasons. His 81 - point performance against Toronto in 2006 was
the second - highest in NBA history, behind only Chamberlain's 100. He has scored at least 50 points 24 times in his career, which is third in league history
behind Jordan (31) and Chamberlain (118); six times Bryant scored at least 60. He was just the third player in NBA history to average 40 points in a calendar
month, which he has accomplished four times.
</item 5>

<item 6>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 6>

<item 7>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 7>

<item 8>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 8>

<item 9>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 9>

<item 10>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 10>
=== END ITEM id=619f6d000dc0cf00 ===
