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

=== ITEM id=b6560514291fe6f4 ===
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
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 1>

<item 2>
Muslim world
The term Muslim world, also known as Islamic world and the Ummah (Arabic: أمة‎, meaning "nation" or "community") has different meanings. In a religious sense,
the Islamic Ummah refers to those who adhere to the teachings of Islam, referred to as Muslims. In a cultural sense, the Muslim Ummah refers to Islamic
civilization, exclusive of non-Muslims living in that civilization. In a modern geopolitical sense, the term "Islamic Nation" usually refers collectively to
Muslim-majority countries, states, districts, or towns.
</item 2>

<item 3>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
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
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 5>

<item 6>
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
</item 6>

<item 7>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 7>

<item 8>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 8>

<item 9>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 9>

<item 10>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 10>
=== END ITEM id=b6560514291fe6f4 ===

=== ITEM id=c61e3ef9c5de5ba5 ===
Gold sentences and facts:
Sentence 0: The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds several annual conferences.
  Fact 0.0: The United States Naval Institute (USNI) is based in Annapolis, Maryland.
  Fact 0.1: The USNI is a private, non-profit, professional military association.
  Fact 0.2: The USNI seeks to offer independent, nonpartisan forums for debate of national defense and security issues.
  Fact 0.3: The Naval Institute publishes magazines and books.
  Fact 0.4: The Naval Institute holds several annual conferences.
Sentence 1: In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
  Fact 1.0: In the Shadow of Greatness is a 2012 book.
  Fact 1.1: In the Shadow of Greatness was written by 33 members of the United States Naval Academy Class of 2002.
  Fact 1.2: In the Shadow of Greatness was published by the United States Naval Institute.
  Fact 1.3: The authors of In the Shadow of Greatness describe how their lives were shaped by their experiences at the Academy.
  Fact 1.4: The authors of In the Shadow of Greatness describe how their lives were shaped by the September 11 attacks.
  Fact 1.5: The authors of In the Shadow of Greatness describe how their lives were shaped by events following graduation.

Retrieved items:
<item 1>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 1>

<item 2>
A Shadow on the Glass
The series follows the characters Llian, a brilliant chronicler from the College of Histories in Chanthed, and Karan, a young woman who owns the humble lands of
Gothryme. "A Shadow on the Glass" was published in 1998 by Penguin Books.
</item 2>

<item 3>
In the Shadow of Greatness
In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval
Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
</item 3>

<item 4>
Weird Shadows Over Innsmouth
Weird Shadows Over Innsmouth is an anthology of Cthulhu Mythos stories edited by Stephen Jones. It was published by Fedogan & Bremer in 2005 in an edition of
2,100 copies of which 100 were signed. The anthology contains a discarded draft of the H. P. Lovecraft novella "The Shadow Over Innsmouth" and several stories
by other authors written as sequels to the Lovecraft story. Eight of the stories are original to this collection. Others first appeared in the magazines "The
Acolyte" and "The Spook" or in anthologies.
</item 4>

<item 5>
United States Naval Institute
The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer
independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds
several annual conferences.
</item 5>

<item 6>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 6>

<item 7>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 7>

<item 8>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 8>

<item 9>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 9>

<item 10>
The Revenge of the Shadow King
The Revenge of the Shadow King is the first volume of three books in the Grey Griffins series written in collaborative writing by American authors Derek Benz
and J.S. Lewis, and published by Orchard Books, an imprint of Scholastic Inc. The book follows the story of four friends who form The Order of the Grey Griffin.
</item 10>
=== END ITEM id=c61e3ef9c5de5ba5 ===

=== ITEM id=42509f690999fca9 ===
Gold sentences and facts:
Sentence 0: Instead, Nanjing, as a popular tourist destination, hosts a series of government-organised events throughout the year. The annual International Plum Blossom Festival held in Plum Blossom Hill, the largest plum collection in China, attracts thousands of tourists both domestically and internationally. Other events include Nanjing Baima Peach Blossom and Kite Festival, Jiangxin Zhou Fruit Festival and Linggu Temple Sweet Osmanthus Festival.
  Fact 0.0: Nanjing is a popular tourist destination.
  Fact 0.1: Nanjing hosts a series of government-organised events throughout the year.
  Fact 0.2: The annual International Plum Blossom Festival is held in Plum Blossom Hill.
  Fact 0.3: Plum Blossom Hill has the largest plum collection in China.
  Fact 0.4: The International Plum Blossom Festival attracts thousands of tourists both domestically and internationally.
  Fact 0.5: Other Nanjing events include the Nanjing Baima Peach Blossom and Kite Festival.
  Fact 0.6: Other Nanjing events include the Jiangxin Zhou Fruit Festival.
  Fact 0.7: Other Nanjing events include the Linggu Temple Sweet Osmanthus Festival.
Sentence 1: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The sex ratio of the city population was 107.31 males to 100 females.
  Fact 1.0: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010.
  Fact 1.1: The statistics in 2011 estimated the total population of Nanjing to be 8.11 million.
  Fact 1.2: The birth rate in Nanjing was 8.86 percent.
  Fact 1.3: The death rate in Nanjing was 6.88 percent.
  Fact 1.4: The urban area of Nanjing had a population of 6.47 million people.
  Fact 1.5: The sex ratio of the Nanjing city population was 107.31 males to 100 females.

Retrieved items:
<item 1>
Miami
Miami (/maɪˈæmi/; Spanish pronunciation: [maiˈami]) is a city located on the Atlantic coast in southeastern Florida and the seat of Miami-Dade County. The
44th-most populated city proper in the United States, with a population of 430,332, it is the principal, central, and most populous city of the Miami
metropolitan area, and the second most populous metropolis in the Southeastern United States after Washington, D.C. According to the U.S. Census Bureau, Miami's
metro area is the eighth-most populous and fourth-largest urban area in the United States, with a population of around 5.5 million.
</item 1>

<item 2>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 2>

<item 3>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 3>

<item 4>
Princeton, Florida
Princeton is a census-designated place (CDP) and unincorporated community in Miami-Dade County, Florida, United States. The population was 22,038 at the 2010
census.
</item 4>

<item 5>
Miami
The government of the City of Miami (proper) uses the mayor-commissioner type of system. The city commission consists of five commissioners which are elected
from single member districts. The city commission constitutes the governing body with powers to pass ordinances, adopt regulations, and exercise all powers
conferred upon the city in the city charter. The mayor is elected at large and appoints a city manager. The City of Miami is governed by Mayor Tomás Regalado
and 5 City commissioners which oversee the five districts in the City. The commission's regular meetings are held at Miami City Hall, which is located at 3500
Pan American Drive on Dinner Key in the neighborhood of Coconut Grove .
</item 5>

<item 6>
Miami
Tourism is also an important industry in Miami. Along with finance and business, the beaches, conventions, festivals and events draw over 38 million visitors
annually into the city, from across the country and around the world, spending $17.1 billion. The Art Deco District in South Beach, is reputed as one of the
most glamorous in the world for its nightclubs, beaches, historical buildings, and shopping. Annual events such as the Sony Ericsson Open, Art Basel, Winter
Music Conference, South Beach Wine & Food Festival, and Mercedes-Benz Fashion Week Miami attract millions to the metropolis every year.
</item 6>

<item 7>
Miami
Construction is currently underway on the Miami Intermodal Center and Miami Central Station, a massive transportation hub servicing Metrorail, Amtrak, Tri-Rail,
Metrobus, Greyhound Lines, taxis, rental cars, MIA Mover, private automobiles, bicycles and pedestrians adjacent to Miami International Airport. Completion of
the Miami Intermodal Center is expected to be completed by winter 2011, and will serve over 150,000 commuters and travelers in the Miami area. Phase I of Miami
Central Station is scheduled to begin service in the spring of 2012, and Phase II in 2013.
</item 7>

<item 8>
Miami
The city proper is home to less than one-thirteenth of the population of South Florida. Miami is the 42nd-most populous city in the United States. The Miami
metropolitan area, which includes Miami-Dade, Broward and Palm Beach counties, had a combined population of more than 5.5 million people, ranked seventh largest
in the United States, and is the largest metropolitan area in the Southeastern United States. As of 2008[update], the United Nations estimates that the Miami
Urban Agglomeration is the 44th-largest in the world.
</item 8>

<item 9>
Miami
Miami is a major center, and a leader in finance, commerce, culture, media, entertainment, the arts, and international trade. In 2012, Miami was classified as
an Alpha−World City in the World Cities Study Group's inventory. In 2010, Miami ranked seventh in the United States in terms of finance, commerce, culture,
entertainment, fashion, education, and other sectors. It ranked 33rd among global cities. In 2008, Forbes magazine ranked Miami "America's Cleanest City", for
its year-round good air quality, vast green spaces, clean drinking water, clean streets, and city-wide recycling programs. According to a 2009 UBS study of 73
world cities, Miami was ranked as the richest city in the United States, and the world's fifth-richest city in terms of purchasing power. Miami is nicknamed the
"Capital of Latin America", is the second largest U.S. city with a Spanish-speaking majority, and the largest city with a Cuban-American plurality.
</item 9>

<item 10>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 10>
=== END ITEM id=42509f690999fca9 ===

=== ITEM id=da57dc10ff198441 ===
Gold sentences and facts:
Sentence 0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population growth rate stood at 2.40%.
  Fact 0.0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people.
  Fact 0.1: Pakistan is the world's fifth-most-populous country.
  Fact 0.2: Pakistan is just behind Indonesia in population.
  Fact 0.3: Pakistan is slightly ahead of Brazil in population.
  Fact 0.4: During 1950-2011, Pakistan's urban population expanded over sevenfold.
  Fact 0.5: During 1950-2011, Pakistan's total population increased by over fourfold.
  Fact 0.6: In the past, Pakistan's population had a relatively high growth rate.
  Fact 0.7: Pakistan's relatively high past growth rate has been changed by moderate birth rates.
  Fact 0.8: Between 1998-2017, Pakistan's average population growth rate stood at 2.40%.
Sentence 1: Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti (1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
  Fact 1.0: Bedari is a Pakistani Urdu black and white film.
  Fact 1.1: Bedari was a classic melodious film of 1956.
  Fact 1.2: Bedari had an identical plot to the Indian film Jagriti (1954).
  Fact 1.3: Bedari had songs like those of the Indian film Jagriti (1954), with replacement of some words.
  Fact 1.4: Bedari's music was taken directly from Jagriti.
  Fact 1.5: Rattan Kumar (Syed Nazir Ali) had moved to Pakistan with his family.
  Fact 1.6: Rattan Kumar acted in Bedari.
  Fact 1.7: Bedari was released in Pakistan in 1956.
  Fact 1.8: Bedari made fabulous business in the first few weeks of exhibition in Pakistan.
  Fact 1.9: Pakistani cinemagoers realized they were watching a plagiarized film.
  Fact 1.10: There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film.
  Fact 1.11: The Censor Board of Pakistan immediately put a ban on Bedari.

Retrieved items:
<item 1>
Saudi Arabia
As of 2017, the population is 33 million. The state's official language is Arabic.
</item 1>

<item 2>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 2>

<item 3>
Bedari
Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti
(1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his
family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it
dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition
of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
</item 3>

<item 4>
Seria, Belait
Seria is a mukim in the Belait District of Brunei. It is about 169 square kilometres in size. It is located in the north-west of the Belait District, bordering
the South China Sea to the north, Mukim Liang to the east, Mukim Labi to the south-east, Mukim Kuala Balai to the south and Mukim Kuala Belait to the west. It
has over 27,000 residents made up of various races, including Malays and Chinese. There is also a Nepalese community in Seria, made up of members of the British
Army's Brigade of Gurkhas. The British Army occupies two camps in Seria since the 1960s, known as the Medicina Lines and the Tuker Lines. As of March 2007, the
"Penghulu" of "Mukim" Seria is Awang Haji Jamail bin Haji Linap who was elected to the office on 12 March 2006.
</item 4>

<item 5>
Darial, Pakistan
Darial is a town in the Islamabad Capital Territory of Pakistan. It is located at 33° 23' 35N 73° 19' 45E with an altitude of 494 metres (1624 feet).
</item 5>

<item 6>
Demsa
Demsa is a Local Government Area of Adamawa State, Nigeria with headquarters located in Demsa. Demsa lies on the Benue River. Population is 180,251. It is
inhabited by ethnic groups such as the Bachama, Batta, Yandang, Bille, Mbula, Maya, Bare and fulani.
</item 6>

<item 7>
Berhale (woreda)
Berahle is one of the woredas in the Afar Region of Ethiopia. Part of the Administrative Zone 2, Berahle's territory includes part of the Afar Depression. This
woreda is bordered on the south by Afdera and Abala, on the southwest by the Tigray Region, on the west by Koneba, on the north by Dallol, and on the northeast
by Eritrea. Towns in Berahle include Berhale and Tiyarabora.
</item 7>

<item 8>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 8>

<item 9>
Demographics of Pakistan
Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and
slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In
the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population
growth rate stood at 2.40%.
</item 9>

<item 10>
Dergajen
Dergajen (or "Derge Agen") is a Tigrayan tabia (municipality) located 19 kilometers east of Kwiha, Ethiopia. The administrative center of the tabia is located
in the village of Aragure. A weekly market is organized in Aragure. According to the 2007 census, 9524 people were living in the tabia, which results in a
population density of 68 inhabitants per square kilometer.
</item 10>
=== END ITEM id=da57dc10ff198441 ===

=== ITEM id=26949bf4fe4a32d3 ===
Gold sentences and facts:
Sentence 0: Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
  Fact 0.0: A Valley girl is a socio-economic stereotype depicting a class of women.
  Fact 0.1: The Valley girl stereotype is characterized by the colloquial California English dialect Valleyspeak.
  Fact 0.2: The Valley girl stereotype is characterized by materialism.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 1.1: Samuel Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.2: Samuel Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.3: Samuel Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: The founding of Sacramento was around an embarcadero.
  Fact 2.2: John Sutter, Sr., the father of John Augustus Sutter, Jr., constructed the embarcadero a few years prior.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 1>

<item 2>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 2>

<item 3>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 3>

<item 4>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 4>

<item 5>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 5>

<item 6>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 6>

<item 7>
Victoria, Texas
Victoria is located 30 miles inland from the Gulf of Mexico. It is a regional hub for a seven - county area known as the ``Golden Crescent '', and serves a
retail trade area of over 250,000 people. Victoria is known as`` The Crossroads'' because of its location within a two - hour drive of Corpus Christi, Houston,
San Antonio, and Austin.
</item 7>

<item 8>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 8>

<item 9>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 9>

<item 10>
Mesquite, Nevada
Mesquite is a U.S. city in Clark County, Nevada, adjacent to the Arizona state line and 80 miles (130 km) northeast of Las Vegas on Interstate 15. As of 2015,
the United States Census estimates that the city had a population of 17,496. The city is located in the Virgin River valley adjacent to the Virgin Mountains in
the northeastern part of the Mojave Desert. It is home to a growing retirement community, as well as several casino resorts and golf courses.
</item 10>

<item 11>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 11>

<item 12>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 12>

<item 13>
Virginia, Lempira
Virginia is located in Lempira Honduras and shares a border with El Salvador. Many Virginians travel to El Salvador to do their shopping, because the Honduran
cities are far away from Virginia.
</item 13>

<item 14>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 14>

<item 15>
Puente Hills Mall
Puente Hills Mall, located in the City of Industry, California, United States, is a major regional shopping center in the San Gabriel Valley region of Los
Angeles County. It is most famous for serving as the filming site for the Twin Pines / Lone Pine Mall for the 1985 movie Back to the Future starring Michael J.
Fox and Christopher Lloyd.
</item 15>

<item 16>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 16>

<item 17>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 17>

<item 18>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 18>

<item 19>
Valley girl
Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
</item 19>

<item 20>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 20>

<item 21>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 21>

<item 22>
Golden Valley, Nevada
Golden Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 1,556 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010, it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 22>

<item 23>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 23>

<item 24>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 24>

<item 25>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 25>

<item 26>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 26>

<item 27>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 27>

<item 28>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 28>

<item 29>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 29>

<item 30>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 30>

<item 31>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 31>

<item 32>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 32>

<item 33>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 33>

<item 34>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 34>

<item 35>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 35>

<item 36>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 36>

<item 37>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 37>

<item 38>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 38>

<item 39>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 39>

<item 40>
Ann Arbor, Michigan
Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur Oak trees. The University of Michigan moved from Detroit to Ann
Arbor in 1837, and the city grew at a rapid rate in the early to mid-20th century. During the 1960s and 1970s, the city gained a reputation as a center for
left-wing politics. Ann Arbor became a focal point for political activism and served as a hub for the civil-rights movement and anti-Vietnam War movement, as
well as various student movements.
</item 40>

<item 41>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 41>

<item 42>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 42>

<item 43>
Savannah, Georgia
Savannah (/ səˈvænə /) is the oldest city in the U.S. state of Georgia and is the county seat of Chatham County. Established in 1733 on the Savannah River, the
city of Savannah became the British colonial capital of the Province of Georgia and later the first state capital of Georgia. A strategic port city in the
American Revolution and during the American Civil War, Savannah is today an industrial center and an important Atlantic seaport. It is Georgia's fifth - largest
city and third - largest metropolitan area.
</item 43>

<item 44>
Victoria (Australia)
After the founding of the colony of New South Wales in 1788, Australia was divided into an eastern half named New South Wales and a western half named New
Holland, under the administration of the colonial government in Sydney. The first European settlement in the area later known as Victoria was established in
October 1803 under Lieutenant-Governor David Collins at Sullivan Bay on Port Phillip. It consisted of 402 people (5 Government officials, 9 officers of marines,
2 drummers, and 39 privates, 5 soldiers' wives, and a child, 307 convicts, 17 convicts' wives, and 7 children). They had been sent from England in HMS Calcutta
under the command of Captain Daniel Woodriff, principally out of fear that the French, who had been exploring the area, might establish their own settlement and
thereby challenge British rights to the continent.
</item 44>

<item 45>
Striation Valley
Striation Valley is a valley trending south-east towards George VI Sound, lying immediately north of Jupiter Glacier, near the east coast of Alexander Island,
Antarctica. The valley was first surveyed by a field party from the Department of Geography at the University of Aberdeen, with British Antarctic Survey
support, in 1978-79. The name derives from glacial striations found on rocks in the valley. The site lies within Antarctic Specially Protected Area (ASPA)
No.147.
</item 45>

<item 46>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 46>

<item 47>
Philadelphia
The Philadelphia dialect, which is spread throughout the Delaware Valley and South Jersey, is part of Mid-Atlantic American English, and as such it is identical
in many ways to the Baltimore dialect. Unlike the Baltimore dialect, however, the Philadelphia accent also shares many similarities with the New York accent.
Thanks to over a century of linguistics data collected by researchers at the University of Pennsylvania, the Philadelphia dialect under sociolinguist William
Labov has been one of the best-studied forms of American English.[f]
</item 47>

<item 48>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 48>

<item 49>
Valley Girls
"Valley Girls" is the twenty-fourth episode of the second season of The CW television series "Gossip Girl". The episode served as a backdoor pilot for a
potential "Gossip Girl" spin-off series set in the 1980s, entitled "Valley Girls". The episode was directed by Mark Piznarski and written by Josh Schwartz and
Stephanie Savage (this was the first episode of the series since "Much 'I Do' About Nothing" to be co-written by Schwartz). It was filmed on location in New
York City, New York and in Los Angeles, California. References to elements of 1980s popular culture were heavily accentuated in the episode, which the producers
hoped would bridge the generation gap between the characters and audience. "Valley Girls" aired on the CW in the United States on May 11, 2009 and was viewed
live by an audience of 2.31 million Americans. Although the episode received generally positive reviews, the spin-off series was not picked up.
</item 49>

<item 50>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 50>
=== END ITEM id=26949bf4fe4a32d3 ===
