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

This file has 3 items.

=== ITEM id=ee3be5de03f83b6d ===
Gold sentences and facts:
Sentence 0: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 0.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu.
  Fact 0.1: Sindhu means 'a large body of water', covering 'river, ocean'.
  Fact 0.2: Sindhu was used as the name of the Indus river.
  Fact 0.3: Sindhu also referred to the tributaries of the Indus river.
  Fact 0.4: The actual term 'hindu' first occurs, according to Gavin Flood, as 'a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu)'.
  Fact 0.5: The term 'hindu' more specifically occurs in the 6th-century BCE inscription of Darius I.
  Fact 0.6: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta.
  Fact 0.7: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India.
  Fact 0.8: The people of India were referred to as Hinduvān (Hindus) in the 8th-century text Chachnama.
  Fact 0.9: Hindavī was used as the adjective for Indian in the 8th-century text Chachnama.
  Fact 0.10: The term 'Hindu' in these ancient records is an ethno-geographical term.
  Fact 0.11: The term 'Hindu' in these ancient records did not refer to a religion.
  Fact 0.12: The Arabic equivalent Al-Hind likewise referred to the country of India.
Sentence 1: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 1.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 1.1: Mountbatten replied that he would see to it that there was no bloodshed and riot.
  Fact 1.2: Mountbatten said he was a soldier and not a civilian.
  Fact 1.3: Mountbatten said that once partition was accepted in principle, he would issue orders to see that there were no communal disturbances anywhere in the country.
  Fact 1.4: Mountbatten said that if there were the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud.
  Fact 1.5: Jagmohan stated that this and what followed shows the 'glaring' 'failure of the government machinery'.
  Fact 1.6: On 3 June 1947, the Congress Working Committee accepted the partition plan.
  Fact 1.7: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 1.8: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 1.9: Gandhi observed maun vrat (day of silence).
  Fact 1.10: Mountbatten visited Gandhi and said he hoped Gandhi would not oppose the partition.
  Fact 1.11: Gandhi replied: 'Have I ever opposed you?'
  Fact 1.12: Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report.
  Fact 1.13: The report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe.
  Fact 1.14: Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan.
  Fact 1.15: East Pakistan and West Pakistan were separated geographically by India.
  Fact 1.16: India was formed out of the majority Hindu regions of British India.
  Fact 1.17: Pakistan was formed from the majority Muslim areas.
Sentence 2: On 29 March 2012 "A Music Fairy" has been screened at University of Ankara under celebration of Pakistan Culutral Week "Jeevay Jeevay Pakistan" arranged by Embassy of Pakistan in Turkey. The documentary is appreciated by the audience.
  Fact 2.0: On 29 March 2012, 'A Music Fairy' was screened at the University of Ankara.
  Fact 2.1: The screening was held under the celebration of Pakistan Culutral Week 'Jeevay Jeevay Pakistan'.
  Fact 2.2: The celebration was arranged by the Embassy of Pakistan in Turkey.
  Fact 2.3: The documentary was appreciated by the audience.

Retrieved items:
<item 1>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 1>

<item 2>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 2>

<item 3>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 3>

<item 4>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 4>

<item 5>
History of India
Classical India refers to the period when much of the Indian subcontinent was reunited under the Gupta Empire (c. 320–550 CE). This period has been called the
Golden Age of India and was marked by extensive achievements in science, technology, engineering, art, dialectic, literature, logic, mathematics, astronomy,
religion, and philosophy that crystallized the elements of what is generally known as Hindu culture. The Hindu-Arabic numerals, a positional numeral system,
originated in India and was later transmitted to the West through the Arabs. Early Hindu numerals had only nine symbols, until 600 to 800 CE, when a symbol for
zero was developed for the numeral system. The peace and prosperity created under leadership of Guptas enabled the pursuit of scientific and artistic endeavors
in India.
</item 5>

<item 6>
Mizraab
Mizraab (Urdu: مضراب, literal English translation: "a plectrum made by hand from a continuous strand of iron used to strike the strings of the sitar") is a
progressive rock and metal band from Karachi, Sindh, Pakistan, formed in 1997. Founded by vocalist, lead guitarist and songwriter, Faraz Anwar, the band's
initial line-up was with Faraz Anwar on vocals, Khalid Khan on bass and Akhtar Qayyum on percussions, since then there had been many changes in the line-up the
only consistent member being Faraz himself. The band have been influential on many contemporary musical artists, and have gained a large cult following despite
garnering little radio or music video airplay.
</item 6>

<item 7>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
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
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 10>

<item 11>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 11>

<item 12>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 12>

<item 13>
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
</item 13>

<item 14>
History of India
Muslim rule started in parts of north India in the 13th century when the Delhi Sultanate was founded in 1206 CE by the Central Asian Turks. The Delhi Sultanate
ruled the major part of northern India in the early 14th century, but declined in the late 14th century when several powerful Hindu states such as the
Vijayanagara Empire, Gajapati Kingdom, Ahom Kingdom, as well as Rajput dynasties and states, such as Mewar dynasty, emerged. The 15th century saw the emergence
of Sikhism. In the 16th century, Mughals came from Central Asia and gradually covered most of India. The Mughal Empire suffered a gradual decline in the early
18th century, which provided opportunities for the Maratha Empire, Sikh Empire and Mysore Kingdom to exercise control over large areas of the subcontinent.
</item 14>

<item 15>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 15>

<item 16>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 16>

<item 17>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 17>

<item 18>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 18>

<item 19>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 19>

<item 20>
A Music Fairy
On 29 March 2012 "A Music Fairy" has been screened at University of Ankara under celebration of Pakistan Culutral Week "Jeevay Jeevay Pakistan" arranged by
Embassy of Pakistan in Turkey. The documentary is appreciated by the audience.
</item 20>
=== END ITEM id=ee3be5de03f83b6d ===

=== ITEM id=6b8abf7079afef5a ===
Gold sentences and facts:
Sentence 0: Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
  Fact 0.0: Changes Two is an album by Charles Mingus.
  Fact 0.1: Changes Two was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City.
  Fact 0.2: The recording sessions for Changes Two were the same sessions that resulted in Mingus' album 'Changes One'.
  Fact 0.3: Atlantic Records initially released Changes Two.
  Fact 0.4: Changes Two was issued on CD by Rhino Records in 1993.
Sentence 1: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 1.0: Charles Mingus was born in Nogales, Arizona.
  Fact 1.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 1.2: Mingus was largely raised in the Watts area of Los Angeles.
  Fact 1.3: Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 1.4: Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 1.5: Mingus was the third great-grandson of the family's founding patriarch.
  Fact 1.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 1.7: Mingus's ancestors included German American, African American, and Native American people.
Sentence 2: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 2.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 2.1: The revived race was held on a Saturday night under the lights.
  Fact 2.2: Phoenix is long considered a popular Indy car track.
  Fact 2.3: Phoenix has a rich history of open wheel races.
  Fact 2.4: Phoenix's open wheel history includes a spectacular crash involving Johnny Rutherford in 1980.
  Fact 2.5: Phoenix's open wheel history includes the final career victory for Indy legend Mario Andretti in 1993.
Sentence 3: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 3.0: Tucson is a city.
  Fact 3.1: Tucson is the county seat of Pima County, Arizona, United States.
  Fact 3.2: Tucson is home to the University of Arizona.
  Fact 3.3: The 2010 United States Census put Tucson's population at 520,116.
  Fact 3.4: The 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 3.5: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 3.6: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 3.7: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 3.8: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 3.9: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 3.10: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 3.11: Tucson is the 33rd largest city in the United States.
  Fact 3.12: Tucson is the 59th largest metropolitan area in the United States.
  Fact 3.13: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 3.14: Tucson earned the nickname Optics Valley.

Retrieved items:
<item 1>
Changes Two
Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted
in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
</item 1>

<item 2>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 2>

<item 3>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 3>

<item 4>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 4>

<item 5>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 5>

<item 6>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 6>

<item 7>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 7>

<item 8>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 8>

<item 9>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 9>

<item 10>
2002 Brazilian Grand Prix
The 2002 Brazilian Grand Prix (formally the XXXI Grande Prêmio Marlboro do Brasil) was a Formula One motor race held on 31 March 2002 at the Autódromo José
Carlos Pace, São Paulo, Brazil. It was the third round of the 2002 Formula One season and the thirty-first Brazilian Grand Prix. The 71-lap race was won by
Ferrari driver Michael Schumacher after starting from the second position. Ralf Schumacher finished second for the Williams team with David Coulthard third in a
McLaren.
</item 10>

<item 11>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 11>

<item 12>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 12>

<item 13>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 13>

<item 14>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 14>

<item 15>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 15>

<item 16>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 16>

<item 17>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 17>

<item 18>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 18>

<item 19>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 19>

<item 20>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 20>
=== END ITEM id=6b8abf7079afef5a ===

=== ITEM id=b6a8dec1d804b3d1 ===
Gold sentences and facts:
Sentence 0: In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth jazz and soft AC stations.
  Fact 0.0: In its early years of existence, the smooth jazz format was considered to be a form of AC.
  Fact 0.1: Smooth jazz was mainly instrumental in its early years.
  Fact 0.2: Smooth jazz bore a stronger resemblance to soft AC-styled music in its early years.
  Fact 0.3: For many years, artists George Benson, Kenny G and Dave Koz had crossover hits.
  Fact 0.4: The crossover hits of George Benson, Kenny G and Dave Koz were played on both smooth jazz and soft AC stations.
Sentence 1: Saxophonic is the seventh studio album by saxophone player Dave Koz. It was released by Capitol Records on October 7, 2003. The album peaked at number 2 on Billboard Jazz Albums chart.
  Fact 1.0: Saxophonic is the seventh studio album by saxophone player Dave Koz.
  Fact 1.1: Saxophonic was released by Capitol Records on October 7, 2003.
  Fact 1.2: Saxophonic peaked at number 2 on the Billboard Jazz Albums chart.

Retrieved items:
<item 1>
Four Compositions (Quartet) 1983
Four Compositions (Quartet) 1983 is an album by American saxophonist and composer Anthony Braxton recorded in 1983 for the Italian Black Saint label.
</item 1>

<item 2>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 2>

<item 3>
Wilber Morris
Wilber Morris recorded widely, and performed with such musicians as Pharoah Sanders, Sonny Simmons, Alan Silva, Joe McPhee, Horace Tapscott, Butch Morris,
Arthur Blythe, Charles Gayle, William Parker, and Billy Bang, Charles Tyler, Dennis Charles, Roy Campbell, Avram Fefer, Alfred 23 Harth, Borah Bergman and
Rashied Ali.
</item 3>

<item 4>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 4>

<item 5>
2 Horns / 2 Rhythm
2 Horns / 2 Rhythm is an album by American jazz trumpeter Kenny Dorham featuring performances with Ernie Henry recorded in 1957 and released on the Riverside
label. This was Henry's last recording session.
</item 5>

<item 6>
The Golden 8
The Golden 8 is an album by American jazz drummer Kenny Clarke and Belgian jazz composer and pianist Francy Boland recorded in Köln in 1961 and released on the
Blue Note label. The album established the relationship which led to the formation of the Kenny Clarke/Francy Boland Big Band.
</item 6>

<item 7>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 7>

<item 8>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 8>

<item 9>
Soundsigns
Soundsigns is an album by the American jazz saxophonist Dewey Redman of performances recorded in 1978 for the Galaxy label.
</item 9>

<item 10>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 10>

<item 11>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 11>

<item 12>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 12>

<item 13>
Studio Sessions, New York 1962
Studio Sessions, New York 1962 is the third volume of "The Private Collection" a series of recordings made by American pianist, composer and bandleader Duke
Ellington for his personal collection which was first released on the LMR label in 1987 and later on the Saja label.
</item 13>

<item 14>
Pretty/Groovy
Pretty/Groovy is an album by jazz trumpeter Chet Baker recorded in 1953 and 1954 (with one track from 1957) and released on the World Pacific label in 1958. The
album compiles tracks previously released on the 1953 10 inch LP "Chet Baker Quartet featuring Russ Freeman" along with previously unissued recordings.
</item 14>

<item 15>
Multidirection
Multidirection is the second album by American jazz pianist Kenny Cox featuring performances recorded in 1969 and released on the Blue Note label. The album was
reissued as bonus tracks with Cox's first Blue Note album "Introducing Kenny Cox".
</item 15>

<item 16>
Arturo Tappin
Arturo Tappin is a smooth jazz and jazz/reggae saxophonist from Barbados. He has performed with Roberta Flack, Monty Alexander, and on an album by Luther
Vandross.
</item 16>

<item 17>
The Main Attraction (album)
The Main Attraction is an album by American jazz guitarist Grant Green featuring performances recorded in 1976 and released on the Kudu label.
</item 17>

<item 18>
Plenty, Plenty Soul
Plenty, Plenty Soul is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1957 and released on the Atlantic label.
</item 18>

<item 19>
The Jazz Skyline
The Jazz Skyline is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1956 and released on the Savoy label.
</item 19>

<item 20>
Jam Session (album)
Jam Session is a live album by American trumpeters Clifford Brown, Clark Terry and Canadian trumpeter Maynard Ferguson featuring tracks recorded in early 1954
and released on the EmArcy label. The album was recorded at the same session that produced Dinah Washington's "Dinah Jams" and is often credited to the Clifford
Brown All Stars.
</item 20>

<item 21>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 21>

<item 22>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 22>

<item 23>
Hello Tomorrow (album)
Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself
provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a
Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
</item 23>

<item 24>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 24>

<item 25>
Seeds from the Underground
Seeds from the Underground is a studio album by Kenny Garrett. It was released on April 10, 2012, on Mack Avenue Records and received two Grammy nominations in
Best Jazz Instrumental Album and Best Improvised Jazz Solo categories, as well as a NAACP Image Award nomination in Outstanding Jazz Album category, a Soul
Train Award nomination in Best Traditional Jazz Artist/Group category, a Jazz Awards nomination for Alto Saxophonist of the Year and an Echo Award win in the
Saxophonist of the Year category.
</item 25>

<item 26>
Rain on the Window
Rain on the Window is an album by English saxophonist John Surman with organist Howard Moody recorded in 2006 and released on the ECM label.
</item 26>

<item 27>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 27>

<item 28>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 28>

<item 29>
Salt Song
Salt Song is an album by jazz saxophonist Stanley Turrentine recorded for the CTI Note label featuring performances by Turrentine with an orchestra arranged by
Eumir Deodato. The CD rerelease added another track.
</item 29>

<item 30>
Saxophonic
Saxophonic is the seventh studio album by saxophone player Dave Koz. It was released by Capitol Records on October 7, 2003. The album peaked at number 2 on
Billboard Jazz Albums chart.
</item 30>

<item 31>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 31>

<item 32>
Three for Shepp
Three for Shepp is the debut album by American saxophonist Marion Brown featuring performances recorded in 1966 for the Impulse! label.
</item 32>

<item 33>
Jazz Contemporary
Jazz Contemporary is an album by American jazz trumpeter Kenny Dorham featuring performances recorded in 1960 and released on the Time label. The album features
the recording debut of pianist Steve Kuhn.
</item 33>

<item 34>
Thinking of Home
Thinking of Home is an album by jazz saxophonist Hank Mobley recorded on July 31, 1970 but not released by the Blue Note label until 1980. It features
performances by Mobley with Woody Shaw, Cedar Walton, Eddie Diehl, Mickey Bass, and Leroy Williams and was Mobley's final recordings for Blue Note, and his 26th
album on the label.
</item 34>

<item 35>
Blues in Time
Gerry Mulligan - Paul Desmond Quartet (later retitled Blues in Time) is a jazz album by Paul Desmond and Gerry Mulligan released in 1957 on the Verve label. The
idea for this album was born in 1954, then postponed till summer of 1957 when Desmond suggested to record some pieces together. Producer Norman Granz managed to
set up the recording date for the first session in August. "Blues in Time" was also reissued on Verve V 8478 with a different cover (see below).
</item 35>

<item 36>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 36>

<item 37>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 37>

<item 38>
Genius + Soul = Jazz
Genius + Soul = Jazz is a 1961 album by Ray Charles featuring big band arrangements by Quincy Jones and Ralph Burns. Charles is accompanied by two groups drawn
from members of The Count Basie Band and from the ranks of top New York session players. It was recorded at the Rudy Van Gelder Studio in two sessions on
December 26 and 27, 1960 and originally released on the Impulse! label as Impulse! A–2.
</item 38>

<item 39>
George Adams (musician)
George Rufus Adams (April 29, 1940 Covington, Georgia – November 14, 1992 New York City) was an American jazz musician who played tenor saxophone, flute and
bass clarinet. He is best known for his work with Charles Mingus, Gil Evans, Roy Haynes and in the quartet he co-led with pianist Don Pullen, featuring bassist
Cameron Brown and drummer Dannie Richmond. He was also known for his idiosyncratic singing.
</item 39>

<item 40>
Reese and the Smooth Ones
Reese and the Smooth Ones is a 1969 album by the Art Ensemble of Chicago recorded in Paris for the French BYG Actuel label. It features performances by Lester
Bowie, Joseph Jarman, Roscoe Mitchell and Malachi Favors Maghostut.
</item 40>

<item 41>
Toshiko Plays Billy Strayhorn
Toshiko Plays Billy Strayhorn (also released as A Tribute to Billy Strayhorn (JAM) and Dedications III (Alfa)) is a jazz album recorded by two different
configurations of the Toshiko Akiyoshi Trio in 1978. It was released on the Discomate record label (and later by Alfa Records) in Japan and on the JAM Record
label in the USA.
</item 41>

<item 42>
Tex Beneke
Gordon Lee "Tex" Beneke (February 12, 1914 – May 30, 2000) was an American saxophonist, singer, and bandleader. His career is a history of associations with
bandleader Glenn Miller and former musicians and singers who worked with Miller. His band is also associated with the careers of Eydie Gormé, Henry Mancini and
Ronnie Deauville. Beneke also solos on the recording the Glenn Miller Orchestra made of their popular song "In The Mood" and sings on another popular Glenn
Miller recording, "Chattanooga Choo Choo". Jazz critic Will Friedwald considers Beneke to be one of the major blues singers who sang with the big bands of the
early 1940s.
</item 42>

<item 43>
Opus de Jazz
Opus de Jazz (subtitled A Hi-Fi Recording for Flute, Vibes, Piano, Bass, Drums) is an album by American jazz vibraphonist Milt Jackson featuring performances
recorded in 1955 and released on the Savoy label.
</item 43>

<item 44>
K. B. Blues
K. B. Blues is an album by guitarist Kenny Burrell recorded in 1957 and originally released on the Japanese Blue Note label in 1979. The tracks were reissued on
CD as part of "" but incorrectly identified as being recorded in 1956.
</item 44>

<item 45>
Una Mas
Una Mas, on the front cover titled "Una Mas (One More Time)", is a jazz album by trumpeter Kenny Dorham and his quintet, released in 1963 on Blue Note as BLP
4127 and BST 84127. The album would be the next-to-last studio session led by the trumpeter, since after 1964, he began to fade and disappear from the jazz
scenes. "Una Mas" features three compositions by Dorham himself and the jazz ballad "If Ever I Would Leave You", originally composed by Loewe/Lerner for the
musical "Camelot".
</item 45>

<item 46>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 46>

<item 47>
M.F. Horn Two
M.F. Horn Two is a 1972 big band jazz album by Canadian jazz trumpeter Maynard Ferguson. It features cover versions of many songs that were popular in the years
leading up to its production, including: "Theme from Shaft" by Isaac Hayes, "Country Road" by James Taylor, "Mother" by John Lennon, "Spinning Wheel" by David
Clayton-Thomas and "Hey Jude" by The Beatles. It also features a track called "Free Wheeler" written by another highly regarded jazz trumpeter and flugelhorn
player, Kenny Wheeler.
</item 47>

<item 48>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 48>

<item 49>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 49>

<item 50>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 50>
=== END ITEM id=b6a8dec1d804b3d1 ===
