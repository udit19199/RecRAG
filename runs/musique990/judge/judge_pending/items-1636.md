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

This file has 5 items.

=== ITEM id=a30f4c124f62f325 ===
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
</item 1>

<item 2>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 2>

<item 3>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 3>

<item 4>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 4>

<item 5>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 5>

<item 6>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 6>

<item 7>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 7>

<item 8>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 8>

<item 9>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 9>

<item 10>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 10>
=== END ITEM id=a30f4c124f62f325 ===

=== ITEM id=40d9f9b9c0c21159 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the four regions through a series of conquests beginning in 1902 with the capture of Riyadh.
  Fact 0.4: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.5: Saudi Arabia has since been an absolute monarchy.
  Fact 0.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.8: The global spread of Wahhabism has been largely financed by the oil and gas trade.
  Fact 0.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.10: The Land of the Two Holy Mosques refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.11: Mecca and Medina are the two holiest places in Islam.
  Fact 0.12: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.13: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.14: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.15: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.16: The state's official language is Arabic.
Sentence 1: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 1.0: Shiraz is the economic center of southern Iran.
  Fact 1.1: The second half of the 19th century witnessed economic developments that greatly changed the economy of Shiraz.
  Fact 1.2: The opening of the Suez Canal in 1869 allowed extensive import into southern Iran of inexpensive European factory-made goods.
  Fact 1.3: These European goods were imported either directly from Europe or via India.
  Fact 1.4: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 1.5: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 1.6: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 1.7: These merchants established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 1.8: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 1.9: Industries in Shiraz such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate.
  Fact 1.10: Shiraz has a major oil refinery.
  Fact 1.11: Shiraz is a major center for Iran's electronic industries.
  Fact 1.12: 53% of Iran's electronic investment has been centered in Shiraz.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel is a country in the Middle East.
  Fact 2.1: Israel is officially the State of Israel.
  Fact 2.2: Israel lies on the southeastern shore of the Mediterranean Sea.
  Fact 2.3: Israel lies on the northern shore of the Red Sea.
  Fact 2.4: Israel has land borders with Lebanon to the north, Syria to the northeast, and Jordan to the east.
  Fact 2.5: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.6: Israel has a land border with Egypt to the southwest.
  Fact 2.7: Israel contains geographically diverse features within its relatively small area.
  Fact 2.8: Israel's economy and technology center is Tel Aviv.
  Fact 2.9: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.10: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.11: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 2.12: In 2017, 74.7% of Israel's population was Jewish.
  Fact 2.13: In 2017, 20.8% of Israel's population was Arab.
  Fact 2.14: In 2017, 4.5% of Israel's population was others.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.8: Because of the undefined boundaries, the exact size of Saudi Arabia remains unknown.
  Fact 3.9: The Saudi government estimate of the country's size is 2,217,949 square kilometres.
  Fact 3.10: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 1>

<item 2>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 2>

<item 3>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 3>

<item 4>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 4>

<item 5>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 5>

<item 6>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 6>

<item 7>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 7>

<item 8>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 8>

<item 9>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 9>

<item 10>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 10>
=== END ITEM id=40d9f9b9c0c21159 ===

=== ITEM id=745329f1ba4a9508 ===
Gold sentences and facts:
Sentence 0: Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on three of the cuts and playing piano throughout.
  Fact 0.0: Oh Yeah is a 1962 album by jazz musician Charles Mingus.
  Fact 0.1: Oh Yeah was recorded in 1961.
  Fact 0.2: On Oh Yeah, the leader Charles Mingus is mainly known as a bassist and composer.
  Fact 0.3: On Oh Yeah, Mingus sings on three of the cuts.
  Fact 0.4: On Oh Yeah, Mingus plays piano throughout.
Sentence 1: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 1.0: Records have been kept at the University of Arizona since 1894.
  Fact 1.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C) on June 19, 1960, and on July 28, 1995.
  Fact 1.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C) on January 7, 1913.
  Fact 1.3: The University of Arizona averages 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 1.4: The University of Arizona averages 26.4 days annually with lows reaching or below freezing.
  Fact 1.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 1.6: There is an average of 49 days with measurable precipitation at the University of Arizona.
  Fact 1.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 1.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 1.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm) in July 1984.
  Fact 1.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm) on October 1, 1983.
  Fact 1.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 1.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm) in 1987.
  Fact 1.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States–Mexico border.
  Fact 2.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census put the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 3.0: Charles Mingus was born in Nogales, Arizona.
  Fact 3.1: His father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 3.2: Mingus was largely raised in the Watts area of Los Angeles.
  Fact 3.3: His maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 3.4: His maternal grandmother was an African-American from the southern United States.
  Fact 3.5: Mingus was the third great-grandson of the family's founding patriarch.
  Fact 3.6: By most accounts, the family's founding patriarch was a German immigrant.
  Fact 3.7: His ancestors included German American, African American, and Native American people.

Retrieved items:
<item 1>
Climate of California
During the cooler winter months (October -- March), the Coachella Valley regularly has the warmest winter temperatures out of any place west of the Rocky
Mountains. East Los Angeles, the Gateway Cities, and parts of the San Gabriel Valley average the warmest winter high temps (72 ° F, 22 ° C) in all of the
western U.S., and Santa Monica averages the warmest winter lows (52 ° F, 11 ° C) in all of the western U.S. Palm Springs, a city in the Coachella Valley,
averages high / low / mean temperatures of 75 ° F / 50 ° F / 63 ° F, (24 ° C / 10 ° C / 17 ° C) respectively during the period of cooler weather from November
to April.
</item 1>

<item 2>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 2>

<item 3>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 3>

<item 4>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 4>

<item 5>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 5>

<item 6>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 6>

<item 7>
Seattle
Autumn, winter, and early spring are frequently characterized by rain. Winters are cool and wet with December, the coolest month, averaging 40.6 °F (4.8 °C),
with 28 annual days with lows that reach the freezing mark, and 2.0 days where the temperature stays at or below freezing all day; the temperature rarely lowers
to 20 °F (−7 °C). Summers are sunny, dry and warm, with August, the warmest month, averaging 66.1 °F (18.9 °C), and with temperatures reaching 90 °F (32 °C) on
3.1 days per year, although 2011 is the most recent year to not reach 90 °F.
</item 7>

<item 8>
The Second Hurricane
The Second Hurricane is an opera in two acts by Aaron Copland to a libretto by Edwin Denby. Specifically written for school performances, it lasts just under an
hour and premiered on April 21, 1937, at the Henry Street Settlement playhouse in New York City. Set in the United States in the 1930s, the opera tells the
story of a group of high school students who become trapped on an island while working to rescue the victims of a hurricane.
</item 8>

<item 9>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 9>

<item 10>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 10>

<item 11>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 11>

<item 12>
Live in Oklahoma 1976
Live in Oklahoma 1976 is a live album by the American Funk band Bootsy's Rubber Band. The album was released in 2001 and represents a collaborative effort
between the Funk To The Max label, based in the Netherlands, and Bootzilla Records in the U.S.. The performance was recorded while Bootsy's Rubber Band was the
support act (along with Sly and the Family Stone) for headliners Parliament-Funkadelic.
</item 12>

<item 13>
Tucson, Arizona
At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995,
and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and
an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with
measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one
month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm).
</item 13>

<item 14>
Rain Is a Good Thing
"Rain Is a Good Thing" is a song co-written and recorded by American country music artist Luke Bryan. It was released in January 2010 as the second single from
his 2009 album "Doin' My Thing". The song became Bryan's first number one hit on the US "Billboard" Hot Country Songs chart for the weeks of July 24 and 31,
2010. Bryan wrote this song with Dallas Davidson.
</item 14>

<item 15>
New York City
In the warmer months, the dew point, a measure of atmospheric moisture, ranges from 57.3 °F (14.1 °C) in June to 62.0 °F (16.7 °C) in August. Extreme
temperatures have ranged from −15 °F (−26 °C), recorded on February 9, 1934, up to 106 °F (41 °C) on July 9, 1936.
</item 15>

<item 16>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 16>

<item 17>
Atlantic City, New Jersey
Summers are typically warm and humid with a July daily average of 75.6 °F (24.2 °C). During this time, the city gets a sea breeze off the ocean that often makes
daytime temperatures much cooler than inland areas, making Atlantic City a prime place for beating the summer heat from June through September. Average highs
even just a few miles west of Atlantic City exceed 85 °F (29 °C) in July. Near the coast, temperatures reach or exceed 90 °F (32 °C) on an average of only 6.8
days a year, but this reaches 21 days at nearby Atlantic City Int'l.[a] Winters are cool, with January averaging 35.5 °F (2 °C). Spring and autumn are erratic,
although they are usually mild with low humidity. The average window for freezing temperatures is November 20 to March 25, allowing a growing season of 239
days. Extreme temperatures range from −9 °F (−23 °C) on February 9, 1934 to 104 °F (40 °C) on August 7, 1918.[b]
</item 17>

<item 18>
Tucson, Arizona
Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898
and March 1922.
</item 18>

<item 19>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 19>

<item 20>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 20>
=== END ITEM id=745329f1ba4a9508 ===

=== ITEM id=66b0a5a58c8a7943 ===
Gold sentences and facts:
Sentence 0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
  Fact 0.0: Most artists became established in other formats before moving to adult contemporary.
  Fact 0.1: Michael Bublé started out as an AC artist.
  Fact 0.2: Josh Groban started out as an AC artist.
  Fact 0.3: Throughout this decade, Nick Lachey became successful thanks to a ballad heavy sound.
  Fact 0.4: Throughout this decade, James Blunt became successful thanks to a ballad heavy sound.
  Fact 0.5: Throughout this decade, John Mayer became successful thanks to a ballad heavy sound.
  Fact 0.6: Throughout this decade, Bruno Mars became successful thanks to a ballad heavy sound.
  Fact 0.7: Throughout this decade, Jason Mraz became successful thanks to a ballad heavy sound.
  Fact 0.8: Throughout this decade, Kelly Clarkson became successful thanks to a ballad heavy sound.
  Fact 0.9: Throughout this decade, Adele became successful thanks to a ballad heavy sound.
  Fact 0.10: Throughout this decade, Clay Aiken became successful thanks to a ballad heavy sound.
  Fact 0.11: Throughout this decade, Susan Boyle became successful thanks to a ballad heavy sound.
  Fact 0.12: Some hot AC and modern rock artists have crossed over into each other.
  Fact 0.13: Soft AC has crossed with country music in this decade.
  Fact 0.14: Country musician Faith Hill has had success on both charts.
  Fact 0.15: Country musician Shania Twain has had success on both charts.
  Fact 0.16: Country musician LeAnn Rimes has had success on both charts.
  Fact 0.17: Country musician Carrie Underwood has had success on both charts.
Sentence 1: Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer - songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected. Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed - up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
  Fact 1.0: The song was originally titled "In Another Life".
  Fact 1.1: Dr. Luke produced the song.
  Fact 1.2: Max Martin produced the song.
  Fact 1.3: Dr. Luke co-wrote the song with Katy Perry.
  Fact 1.4: Max Martin co-wrote the song with Katy Perry.
  Fact 1.5: The song is a midtempo pop song.
  Fact 1.6: The song is positioned on the piece of E major.
  Fact 1.7: The song has a tempo of 134 beats per minute.
  Fact 1.8: Joanna Holcombe from Yahoo! Music noted that the song is about first loves.
  Fact 1.9: Leah Greenblatt from Entertainment Weekly said the song is a midtempo ode to a summer-after-high-school love.
  Fact 1.10: Leah Greenblatt recalls sharing Mustang makeout sessions to Radiohead with that love.
  Fact 1.11: Michael Wood from Spin magazine said the song is one of the album's quieter cuts.
  Fact 1.12: Michael Wood said the song recalls Perry's singer-songwriter days at L.A.'s Hotel Café.
  Fact 1.13: The song follows the chord progression of E -- G♯m -- C♯m -- A.
  Fact 1.14: Perry's vocal range spans from B to E.
  Fact 1.15: Kitty Empire noticed that Perry's vocal is wistful throughout the song.
  Fact 1.16: Kitty Empire noticed that the references to June and Johnny Cash were unexpected.
  Fact 1.17: Rob Sheffield from Rolling Stone stated that when Perry sings 'I was June, and you were my Johnny Cash,' it is understood she is thinking of the scrubbed-up Hollywood version of June and Johnny, from Walk the Line.
  Fact 1.18: In 2017, the singer revealed that "The One That Got Away" was about Josh Groban.

Retrieved items:
<item 1>
Adult contemporary music
AC radio stations may play mainstream music, but they will exclude hip hop, dance tracks, hard rock, and some forms of teen pop, as they are less popular
amongst the target demographic of these radio stations, which is intended for an adult audience. AC radio often targets the 25–44 age group, the demographic
that has received the most attention from advertisers since the 1960s. A common practice in recent years is that many adult contemporary stations play less
newer music because they also give ample airtime to hits of the past, so the de-emphasis on new songs slows the progression of the AC chart.
</item 1>

<item 2>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 2>

<item 3>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 3>

<item 4>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 4>

<item 5>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 5>

<item 6>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 6>

<item 7>
Adult contemporary music
A notable pattern that developed during the 2000s and 2010s has been for certain pop songs to have lengthy runs on AC charts, even after the songs have fallen
off the Hot 100. Adrian Moreira, senior vice president for adult music for RCA Music Group, said, "We've seen a fairly tidal shift in what AC will play". Rather
than emphasizing older songs, adult contemporary was playing many of the same songs as top 40 and adult top 40, but only after the hits had become established.
An article on MTV's website by Corey Moss describes this trend: "In other words, AC stations are where pop songs go to die a very long death. Or, to optimists,
to get a second life."
</item 7>

<item 8>
Adult contemporary music
One big impetus for the development of the AC radio format was that, when rock and roll music first became popular in the mid-1950s, many more conservative
radio stations wanted to continue to play current hit songs while shying away from rock. These middle of the road (or "MOR") stations also frequently included
older, pre-rock-era adult standards and big band titles to further appeal to adult listeners who had grown up with those songs.
</item 8>

<item 9>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 9>

<item 10>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 10>
=== END ITEM id=66b0a5a58c8a7943 ===

=== ITEM id=dcefa704cdfb2280 ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia-Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The commission was established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 0.2: The commission was officially created to investigate acts of violence around the independence referendum held in East Timor in 1999.
  Fact 0.3: The commission sought to find the 'conclusive truth' behind the events.
  Fact 0.4: After holding private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 0.5: The commission handed the final report to the presidents of both nations.
  Fact 0.6: Indonesian President Susilo Bambang Yudhoyono fully endorsed the final report.
  Fact 0.7: The report provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 0.8: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Satyo Husodo (born on February 22, 1983) is an Indonesian footballer that currently plays for PS Barito Putera in the Liga Indonesia Premier Division (LI).
  Fact 1.0: Satyo Husodo was born on February 22, 1983.
  Fact 1.1: Satyo Husodo is an Indonesian footballer.
  Fact 1.2: Satyo Husodo currently plays for PS Barito Putera.
  Fact 1.3: Satyo Husodo currently plays in the Liga Indonesia Premier Division (LI).
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: The full name of Timor-Leste in Tetum is Repúblika Demokrátika Timór Lorosa'e.
  Fact 2.1: The full name of Timor-Leste in Portuguese is República Democrática de Timor-Leste.
  Fact 2.2: The motto of Timor-Leste in Portuguese is 'Unidade, Acção, Progresso'.
  Fact 2.3: The motto of Timor-Leste in Tetum is 'Unidade, Asaun, Progresu'.
  Fact 2.4: The motto means 'Unity, Action, Progress'.
  Fact 2.5: The anthem of Timor-Leste is 'Pátria' in Portuguese, meaning 'Fatherland'.
  Fact 2.6: The capital and largest city of Timor-Leste is Dili.
  Fact 2.7: Dili's coordinates are 8°20′S 125°20′E.
  Fact 2.8: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 2.9: Timor-Leste has 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 2.10: In 2010, 96.9% of the population was Roman Catholic.
  Fact 2.11: In 2010, 3.1% of the population followed other religions.
  Fact 2.12: The demonym of Timor-Leste is East Timorese, Timorese, or Maubere (informal).
  Fact 2.13: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 2.14: The president of Timor-Leste is Francisco Guterres.
  Fact 2.15: The prime minister of Timor-Leste is Mari Alkatiri.
  Fact 2.16: The legislature of Timor-Leste is the National Parliament.
  Fact 2.17: Timor-Leste was formed from Portuguese Timor in the 16th century.
  Fact 2.18: Timor-Leste declared independence on 28 November 1975.
  Fact 2.19: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 2.20: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 2.21: Timor-Leste's independence was restored on 20 May 2002.
  Fact 2.22: The total area of Timor-Leste is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 2.23: Timor-Leste's water area is negligible.
  Fact 2.24: The 2015 census population of Timor-Leste was 1,167,242.
  Fact 2.25: The population density of Timor-Leste is 78 per km² (202.0 per sq mi).
  Fact 2.26: The 2017 estimate of Timor-Leste's GDP (PPP) total is $4.567 billion.
  Fact 2.27: The 2017 estimate of Timor-Leste's GDP (PPP) per capita is $5,479, ranked 148th.
  Fact 2.28: The 2014 estimate of Timor-Leste's GDP (nominal) total is $2.498 billion.
  Fact 2.29: The 2014 estimate of Timor-Leste's GDP (nominal) per capita is $3,330.
  Fact 2.30: The 2015 HDI of Timor-Leste is 0.605, medium, ranked 133rd.
  Fact 2.31: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 2.32: Timor-Leste's time zone is UTC+9.
  Fact 2.33: Timor-Leste drives on the left.
  Fact 2.34: The calling code of Timor-Leste is +670.
  Fact 2.35: The ISO 3166 code of Timor-Leste is TL.
  Fact 2.36: The internet TLD of Timor-Leste is .tl.
  Fact 2.37: The website of Timor-Leste is timor-leste.gov.tl.
  Fact 2.38: Fifteen further 'national languages' are recognised by the Constitution of Timor-Leste.
  Fact 2.39: Centavo coins are also used in Timor-Leste.
  Fact 2.40: The .tp internet TLD has been phased out.

Retrieved items:
<item 1>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 1>

<item 2>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 2>

<item 3>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 3>

<item 4>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 4>

<item 5>
Satyo Husodo
Satyo Husodo (born on February 22, 1983) is an Indonesian footballer that currently plays for PS Barito Putera in the Liga Indonesia Premier Division (LI).
</item 5>

<item 6>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 6>

<item 7>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 7>

<item 8>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 8>

<item 9>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 9>

<item 10>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 10>
=== END ITEM id=dcefa704cdfb2280 ===
