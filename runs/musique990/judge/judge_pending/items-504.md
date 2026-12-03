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

=== ITEM id=a1fb072db39be5ac ===
Gold sentences and facts:
Sentence 0: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 0.0: The Warsaw Treaty's organization was two-fold.
  Fact 0.1: The Political Consultative Committee of the Warsaw Treaty handled political matters.
  Fact 0.2: The Combined Command of Pact Armed Forces of the Warsaw Treaty controlled the assigned multi-national forces.
  Fact 0.3: The Warsaw Treaty organization had headquarters in Warsaw, Poland.
  Fact 0.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 0.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 0.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 0.7: Although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
Sentence 1: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 1.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 1.1: Each new monarch typically conceded the Polish nobility further privileges.
  Fact 1.2: These privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 1.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 1.4: The king of Poland was elected by all interested members of hereditary nobility.
  Fact 1.5: Poland was considered to be the property of the hereditary nobility, not of the king or the ruling dynasty.
  Fact 1.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 1.7: The old royal dynasty was first the Piasts, then the Jagiellons.
  Fact 1.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 2: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941 after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
  Fact 2.0: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states such as British India.
  Fact 2.1: Within days of the start of the war, the independent Dominions of the British Commonwealth joined the Allies: Australia, Canada, New Zealand and South Africa.
  Fact 2.2: After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies.
  Fact 2.3: The Soviet Union first cooperated with Germany in invading Poland while remaining neutral in the Allied-Axis conflict.
  Fact 2.4: The Soviet Union joined the Allies in June 1941 after being invaded by Germany.
  Fact 2.5: The United States provided war materiel and money to the Allies all along.
  Fact 2.6: The United States officially joined the Allies in December 1941 after the Japanese attack on Pearl Harbor.
  Fact 2.7: China had been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937.
  Fact 2.8: China officially joined the Allies in 1941.

Retrieved items:
<item 1>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 1>

<item 2>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 2>

<item 3>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 3>

<item 4>
Molotov–Ribbentrop Pact
Nazi Germany terminated the Molotov–Ribbentrop Pact at 03:15 on 22 June 1941 by launching a massive attack on the Soviet positions in eastern Poland which
marked the beginning of the invasion of the Soviet Union known as Operation Barbarossa. Stalin had ignored several warnings that Germany was likely to invade,
and ordered no 'full-scale' mobilization of forces although the mobilization was ongoing. After the launch of the invasion, the territories gained by the Soviet
Union as a result of the Molotov–Ribbentrop Pact were lost in a matter of weeks. Within six months, the Soviet military had suffered 4.3 million casualties, and
Germany had captured three million Soviet prisoners. The lucrative export of Soviet raw materials to Nazi Germany over the course of the Nazi–Soviet economic
relations (1934–41) continued uninterrupted until the outbreak of hostilities. The Soviet exports in several key areas enabled Germany to maintain its stocks of
rubber and grain from the first day of the invasion until October 1941.
</item 4>

<item 5>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 6>

<item 7>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 7>

<item 8>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 8>

<item 9>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 9>

<item 10>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 10>
=== END ITEM id=a1fb072db39be5ac ===

=== ITEM id=38f9970ea80dec65 ===
Gold sentences and facts:
Sentence 0: Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records in the academic, political, social media, literature and cultural worlds in Indonesia.
  Fact 0.0: Denny Januar Ali is known as Denny JA.
  Fact 0.1: Denny JA was born on 4 January 1963.
  Fact 0.2: Denny JA was born in Palembang, South Sumatra.
  Fact 0.3: Denny JA is an intellectual entrepreneur.
  Fact 0.4: Denny JA is a best-selling author.
Sentence 1: The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential as a military base to both the Allies and the Japanese.
  Fact 1.0: Denny JA holds records in the academic world in Indonesia.
  Fact 1.1: Denny JA holds records in the political world in Indonesia.
  Fact 1.2: Denny JA holds records in the social media world in Indonesia.
  Fact 1.3: Denny JA holds records in the literature world in Indonesia.
  Fact 1.4: Denny JA holds records in the cultural world in Indonesia.

Retrieved items:
<item 1>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 1>

<item 2>
Battle of Leuven (1831)
The Battle of Leuven was a battle of the Ten Days' Campaign during the Belgian Revolution. The battle took place on 12 August and officially ended on 13 August
1831. The Dutch army defeated the Belgian rebels, but were forced to withdraw in order to avoid war with France, as a large French army under Maréchal Gérard
had crossed the border to support the Belgian rebels. They concluded a truce with the Belgians, allowing them to take the city for a few hours on 13 August.
</item 2>

<item 3>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 3>

<item 4>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 4>

<item 5>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 5>

<item 6>
Pesanggrahan, South Jakarta
Pesanggrahan is a subdistrict of South Jakarta, one of the administrative city which forms the capital territory of Jakarta, Indonesia. The Pesanggrahan River
flows along the eastern edge of Pesanggrahan Subdistrict. To the west of Pesanggrahan Subdistrict is Tangerang Regency, Banten Province.
</item 6>

<item 7>
Battle of Palembang
The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch
Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on
Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential
as a military base to both the Allies and the Japanese.
</item 7>

<item 8>
Battle of Badr
Battle of Badr Part of the Muslim - Quraish Wars Scene from Siyer - i Nebi, Hamza and Ali leading the Muslim armies at Badr. The writing is Ottoman Naskh. Date
13 March 624 CE / 17 Ramadan, 2 AH Location At the wells of Badr, 70 mi (110 km) southwest of Medina Result Decisive Muslim victory Belligerents Muslims of
Medina Quraish of Mecca Commanders and leaders Muhammad Hamza ibn Abd al - Muttalib Ali ibn Abi Talib Abu - Bakr Umar ibn Al - Khattab Abu Jahl ⱶ Utba ibn
Rabi'ah ⱶ Umayyah ibn Khalaf ⱶ Hind al - Hunnud Strength 313 infantry and cavalry: 2 horses and 70 camels 950 infantry and cavalry: 100 horses and 170 camels
Casualties and losses 14 killed 70 killed, 70 prisoners
</item 8>

<item 9>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 9>

<item 10>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 10>
=== END ITEM id=38f9970ea80dec65 ===

=== ITEM id=1f78c909c7e67b65 ===
Gold sentences and facts:
Sentence 0: At the end of the 16th century, England and the Netherlands began to challenge Portugal's monopoly of trade with Asia, forming private joint-stock companies to finance the voyages—the English, later British, East India Company and the Dutch East India Company, chartered in 1600 and 1602 respectively. The primary aim of these companies was to tap into the lucrative spice trade, an effort focused mainly on two regions; the East Indies archipelago, and an important hub in the trade network, India. There, they competed for trade supremacy with Portugal and with each other. Although England ultimately eclipsed the Netherlands as a colonial power, in the short term the Netherlands' more advanced financial system and the three Anglo-Dutch Wars of the 17th century left it with a stronger position in Asia. Hostilities ceased after the Glorious Revolution of 1688 when the Dutch William of Orange ascended the English throne, bringing peace between the Netherlands and England. A deal between the two nations left the spice trade of the East Indies archipelago to the Netherlands and the textiles industry of India to England, but textiles soon overtook spices in terms of profitability, and by 1720, in terms of sales, the British company had overtaken the Dutch.
  Fact 0.0: At the end of the 16th century, England and the Netherlands began to challenge Portugal's monopoly of trade with Asia.
  Fact 0.1: England and the Netherlands formed private joint-stock companies to finance the voyages.
  Fact 0.2: The English, later British, East India Company was chartered in 1600.
  Fact 0.3: The Dutch East India Company was chartered in 1602.
  Fact 0.4: The primary aim of these companies was to tap into the lucrative spice trade.
  Fact 0.5: The spice trade effort focused mainly on two regions: the East Indies archipelago and India.
  Fact 0.6: India was an important hub in the trade network.
  Fact 0.7: The companies competed for trade supremacy with Portugal and with each other.
  Fact 0.8: England ultimately eclipsed the Netherlands as a colonial power.
  Fact 0.9: In the short term, the Netherlands had a more advanced financial system.
  Fact 0.10: The three Anglo-Dutch Wars of the 17th century left the Netherlands with a stronger position in Asia.
  Fact 0.11: Hostilities ceased after the Glorious Revolution of 1688, when the Dutch William of Orange ascended the English throne.
  Fact 0.12: The end of hostilities brought peace between the Netherlands and England.
  Fact 0.13: A deal between the two nations left the spice trade of the East Indies archipelago to the Netherlands.
  Fact 0.14: The deal left the textiles industry of India to England.
  Fact 0.15: Textiles soon overtook spices in terms of profitability.
  Fact 0.16: By 1720, in terms of sales, the British company had overtaken the Dutch.
Sentence 1: The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire). Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a ``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but this plan was ended by the Battle of Chinsurah. After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also abolished.
  Fact 1.0: The break-up of the centralised Mughal empire by 1750 led to the creation of numerous semi-independent kingdoms.
  Fact 1.1: These kingdoms were all provinces of the former Mughal empire.
  Fact 1.2: Nawab Siraj ud-Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757.
  Fact 1.3: Thereafter the Nawab of Bengal became a 'puppet ruler' depending on military support from the British East India Company to secure his throne.
  Fact 1.4: Siraj-ud-Daulah was replaced by Mir Jaffer.
  Fact 1.5: Robert Clive personally led Mir Jaffer to the throne after the British triumph in the battle.
  Fact 1.6: Mir Jaffer briefly tried to re-assert his power by allying with the Dutch.
  Fact 1.7: The Battle of Chinsurah ended this plan.
  Fact 1.8: After the defeat at the Battle of Buxar, the Mughal Emperor Shah Alam II granted the Diwani (revenue collection) of Bengal to the British East India Company in August 1765.
  Fact 1.9: The East India Company appointed Warren Hastings as their first Governor General of Bengal in 1773.
  Fact 1.10: After these events, the Nawab's authority became restricted.
  Fact 1.11: By 1773, the British East India Company asserted much authority.
  Fact 1.12: By 1773, the British East India Company formed the Bengal Presidency over areas ruled by the Nawabs, i.e. the Bengal subah, along with some other regions.
  Fact 1.13: By 1773, the British East India Company abolished the system of Dual Government.
  Fact 1.14: In 1793, during Nawab Mubarak ud-Daulah's reign, the Nizamat (military power, civil and criminal justice) was abolished.
  Fact 1.15: In 1793, the British East India Company annexed this former Mughal province as part of its empire.
  Fact 1.16: In 1793, the British East India Company took complete control of the region.
  Fact 1.17: In 1793, the Nawabs of Bengal became mere pensioners of the British East India Company.
  Fact 1.18: All the Diwan offices except the Diwan Ton were also abolished.

Retrieved items:
<item 1>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 1>

<item 2>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 2>

<item 3>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 3>

<item 4>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 4>

<item 5>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 5>

<item 6>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 6>

<item 7>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 7>

<item 8>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 8>

<item 9>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 9>

<item 10>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 10>
=== END ITEM id=1f78c909c7e67b65 ===

=== ITEM id=0668b970dc8f21cb ===
Gold sentences and facts:
Sentence 0: Seria is a mukim in the Belait District of Brunei. It is about 169 square kilometres in size. It is located in the north-west of the Belait District, bordering the South China Sea to the north, Mukim Liang to the east, Mukim Labi to the south-east, Mukim Kuala Balai to the south and Mukim Kuala Belait to the west. It has over 27,000 residents made up of various races, including Malays and Chinese. There is also a Nepalese community in Seria, made up of members of the British Army's Brigade of Gurkhas. The British Army occupies two camps in Seria since the 1960s, known as the Medicina Lines and the Tuker Lines. As of March 2007, the "Penghulu" of "Mukim" Seria is Awang Haji Jamail bin Haji Linap who was elected to the office on 12 March 2006.
  Fact 0.0: Seria is a mukim in the Belait District of Brunei.
  Fact 0.1: Seria is about 169 square kilometres in size.
  Fact 0.2: Seria is located in the north-west of the Belait District.
  Fact 0.3: Seria borders the South China Sea to the north.
  Fact 0.4: Seria borders Mukim Liang to the east.
  Fact 0.5: Seria borders Mukim Labi to the south-east.
  Fact 0.6: Seria borders Mukim Kuala Balai to the south.
  Fact 0.7: Seria borders Mukim Kuala Belait to the west.
  Fact 0.8: Seria has over 27,000 residents made up of various races, including Malays and Chinese.
  Fact 0.9: There is a Nepalese community in Seria made up of members of the British Army's Brigade of Gurkhas.
  Fact 0.10: The British Army has occupied two camps in Seria since the 1960s.
  Fact 0.11: The two British Army camps in Seria are known as the Medicina Lines and the Tuker Lines.
  Fact 0.12: As of March 2007, the Penghulu of Mukim Seria is Awang Haji Jamail bin Haji Linap.
  Fact 0.13: Awang Haji Jamail bin Haji Linap was elected to the office of Penghulu of Mukim Seria on 12 March 2006.
Sentence 1: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 1.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 1.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 1.2: The season is called Lose It All because it is the biggest show of this Brunei series.
  Fact 1.3: The season aims to prove to people that they should keep losing weight, whether on the ranch or outside the ranch.
  Fact 1.4: The third season of The Biggest Loser Brunei premiered March 13, 2012.
  Fact 1.5: The third season introduced the new trainer Cristine Phoebe.
  Fact 1.6: Cristine Phoebe replaced Juliana Mikael, who did not return for her third season.
Sentence 2: Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully monetize the format and provide the foundation for financial success enjoyed to this day
  Fact 2.0: Soft rock reached its commercial peak in the mid-to-late 1970s.
  Fact 2.1: Soft rock acts at that peak included Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America, and the reformed Fleetwood Mac.
  Fact 2.2: Fleetwood Mac's album Rumours (1977) was the best-selling album of the decade.
  Fact 2.3: By 1977, some radio stations, such as New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format.
  Fact 2.4: By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey.
  Fact 2.5: Walter Sabo and his team at NBC brought major personalities from the AM Band to the FM Band.
  Fact 2.6: Walter Sabo and his team at NBC took the format from a background to a foreground listening experience.
  Fact 2.7: Radio personalities Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker were added as major radio stars.
  Fact 2.8: The addition of these radio stars made it possible to fully monetize the format.
  Fact 2.9: The addition of these radio stars provided the foundation for the financial success enjoyed to this day.

Retrieved items:
<item 1>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 1>

<item 2>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 2>

<item 3>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 3>

<item 4>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 4>

<item 5>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 5>

<item 6>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 6>

<item 7>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 7>

<item 8>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 8>

<item 9>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 9>

<item 10>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 10>
=== END ITEM id=0668b970dc8f21cb ===

=== ITEM id=56a6e3d2d0941b7a ===
Gold sentences and facts:
Sentence 0: Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe, specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
  Fact 0.0: Paul Bettany was born on 27 May 1971.
  Fact 0.1: Paul Bettany is an English actor.
  Fact 0.2: Paul Bettany is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe.
  Fact 0.3: Paul Bettany appeared in the Marvel Cinematic Universe films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016).
  Fact 0.4: Paul Bettany first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000).
  Fact 0.5: Paul Bettany appeared in director Brian Helgeland's film A Knight's Tale (2001).
  Fact 0.6: Paul Bettany has appeared in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and The Da Vinci Code (2006).
  Fact 0.7: The Da Vinci Code (2006) is an adaptation of the novel of the same name.
Sentence 1: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film "A Beautiful Mind" starring Russell Crowe, Jennifer Connelly (who won the Academy Award for Best Supporting Actress for her role as "Alicia Nash"), Christopher Plummer and Paul Bettany. The original score and songs were composed and conducted by James Horner.
  Fact 1.0: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film A Beautiful Mind.
  Fact 1.1: The film A Beautiful Mind stars Russell Crowe, Jennifer Connelly, Christopher Plummer and Paul Bettany.
  Fact 1.2: Jennifer Connelly won the Academy Award for Best Supporting Actress for her role as Alicia Nash in A Beautiful Mind.
  Fact 1.3: The original score and songs of A Beautiful Mind were composed and conducted by James Horner.

Retrieved items:
<item 1>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 1>

<item 2>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 2>

<item 3>
Black Widow (Natasha Romanova)
Feige indicated interest in doing a solo Black Widow film in September 2010 and in February 2014, development work had begun on it, with Jac Schaeffer hired in
January 2018 to write the script. That July, Cate Shortland was hired to direct. Previously, director Neil Marshall had expressed interest in directing the
film. Black Widow appears in the 2013 direct - to - video anime film Iron Man: Rise of Technovore, voiced by Clare Grant. Black Widow teams up with The Punisher
in the anime film Avengers Confidential: Black Widow & Punisher, voiced by Jennifer Carpenter.
</item 3>

<item 4>
Samuel L. Jackson
With Jackson's permission, his likeness was used for the Ultimate version of the Marvel Comics character Nick Fury. He has also played Fury in the Marvel
Cinematic Universe (MCU) films Iron Man (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), The Avengers (2012), Captain America:
The Winter Soldier (2014), and Avengers: Age of Ultron (2015) as well as the TV show Marvel's Agents of S.H.I.E.L.D..
</item 4>

<item 5>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 5>

<item 6>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 6>

<item 7>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015), Captain America: Civil War (2016), Avengers: Infinity War (2018) and the Untitled Avengers film (2019) as a part of the Marvel Cinematic Universe
franchise.
</item 7>

<item 8>
Black Widow (Natasha Romanova)
In 2004, Lionsgate Entertainment announced that a Black Widow motion picture, featuring the Natasha Romanova version, was in the script stage by screenwriter -
director David Hayter. Lionsgate subsequently dropped the project. The Ultimate version of Black Widow appears in the Ultimate Avengers animated direct - to -
video movie and its sequel, Ultimate Avengers 2, voiced by Olivia d'Abo. Scarlett Johansson portrays Natasha Romanoff / Black Widow in the Marvel Cinematic
Universe, beginning in 2010. Johansson made her debut appearance in Iron Man 2. She was cast after a scheduling conflict forced Emily Blunt to drop out of the
part. Johansson reprised the role in The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of Ultron (2015), Captain America: Civil War
(2016), Avengers: Infinity War (2018) and will do so again for Infinity War's untitled 2019 sequel.
</item 8>

<item 9>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015) and Captain America: Civil War (2016) as a part of the Marvel Cinematic Universe franchise.
</item 9>

<item 10>
Iron Man (2008 film)
Iron Man is a 2008 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Paramount
Pictures. It is the first film in the Marvel Cinematic Universe (MCU). The film was directed by Jon Favreau, with a screenplay by the writing teams of Mark
Fergus and Hawk Ostby and Art Marcum and Matt Holloway. It stars Robert Downey Jr. as Tony Stark / Iron Man, alongside Terrence Howard, Jeff Bridges, Shaun
Toub, and Gwyneth Paltrow. In Iron Man, Tony Stark, an industrialist and master engineer, builds a powered exoskeleton and becomes the technologically advanced
superhero Iron Man.
</item 10>
=== END ITEM id=56a6e3d2d0941b7a ===

=== ITEM id=15eed902a711d7f1 ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 0.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 0.5: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 0.6: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
  Fact 1.0: Ban Kenpha is a village in Houaphanh Province, northeastern Laos.
  Fact 1.1: Ban Kenpha is northeast of Vieng Kham.
  Fact 1.2: Ban Kenpha is not far from Muang Xon.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 2.2: The Toungoo dynasty restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the Toungoo kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the Toungoo kingdom faced a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 3.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.3: Myanmar lies to the southeast of the Himalayas.
  Fact 3.4: The Bay of Bengal is to the west of Myanmar.
  Fact 3.5: The Andaman Sea is to the south of Myanmar.
  Fact 3.6: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 1>

<item 2>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 2>

<item 3>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 3>

<item 4>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 4>

<item 5>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 5>

<item 6>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 6>

<item 7>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 7>

<item 8>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 8>

<item 9>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 9>

<item 10>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 10>
=== END ITEM id=15eed902a711d7f1 ===

=== ITEM id=8299e081a8b0e819 ===
Gold sentences and facts:
Sentence 0: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 0.0: The television industry developed in New York.
  Fact 0.1: The television industry is a significant employer in New York City's economy.
  Fact 0.2: The three major American broadcast networks ABC, CBS and NBC are all headquartered in New York.
  Fact 0.3: Many cable networks are based in New York City.
  Fact 0.4: Cable networks based in New York City include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 0.5: The City of New York operates a public broadcast service, NYCTV.
  Fact 0.6: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
Sentence 1: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 1.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 1.1: The Celebrity Big Brother season will air during the winter of the 2017–18 network television season on CBS.
  Fact 1.2: The Celebrity Big Brother season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 1.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 1.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 1.5: Allison Grodner and Rich Meehan will return as executive producers of Celebrity Big Brother.
  Fact 1.6: Celebrity Big Brother will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 1.7: CBS announced that Celebrity Big Brother is set to premiere on February 7, 2018.
  Fact 1.8: CBS announced that Celebrity Big Brother is set to conclude on February 25, 2018.
Sentence 2: "The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father, leaves Illinois in 1842 to seek a new life for his three children in Oregon.
  Fact 2.0: "The Chisholms" is akin to the unsuccessful 1977 NBC venture "The Oregon Trail".
  Fact 2.1: In "The Oregon Trail", Rod Taylor's character Evan Thorpe, a widowed father, leaves Illinois in 1842.
  Fact 2.2: In "The Oregon Trail", Evan Thorpe seeks a new life for his three children in Oregon.

Retrieved items:
<item 1>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 1>

<item 2>
Chris Bury
Christopher Robert "Chris" Bury (born December 10, 1953) is an American journalist at Al Jazeera America, where he is a correspondent for America Tonight. He is
best known for being a correspondent at ABC News "Nightline", where he also served as substitute anchor. Bury was also a national correspondent based in Chicago
for "World News with Diane Sawyer" and "Good Morning America".
</item 2>

<item 3>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 3>

<item 4>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 5>

<item 6>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 6>

<item 7>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 7>

<item 8>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 8>

<item 9>
American Chronicles
American Chronicles is a documentary television program that was broadcast by Fox Broadcasting Company as part of its 1990 fall lineup.
</item 9>

<item 10>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 10>
=== END ITEM id=8299e081a8b0e819 ===

=== ITEM id=ca4a11be97d9744e ===
Gold sentences and facts:
Sentence 0: Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological Department's collection.
  Fact 0.0: Ma Thanegi records that the first use of the name 'Mranma' for the country is found on a 3 feet (91 cm) high stone inscription.
  Fact 0.1: The stone inscription is dated 597 ME (Traditional Burmese calendar), or 1235 CE.
  Fact 0.2: The stone is from the reign of Kyaswa (1234-1250).
  Fact 0.3: Kyaswa was the son of King Htilominlo (Nadaungmya) of Bagan.
  Fact 0.4: The stone is written in early Burmese script.
  Fact 0.5: The middle of the front side of the stone is damaged.
  Fact 0.6: The first line of the better-protected reverse side clearly shows မြန်မာပြည် ('Mranma kingdom').
  Fact 0.7: The inscription is known as the 'Yadana Kon Htan Inscription'.
  Fact 0.8: At present the stone is in Bagan.
  Fact 0.9: The stone is recorded as stone number 43 in the Archaeological Department's collection.
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 1.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: To the west of Myanmar is the Bay of Bengal.
  Fact 2.5: To the south of Myanmar is the Andaman Sea.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 3.0: A Don is a village in south-eastern Laos.
  Fact 3.1: A Don is near the border with Vietnam.
  Fact 3.2: A Don is located in Kaleum District.
  Fact 3.3: A Don is located in Sekong Province.

Retrieved items:
<item 1>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 1>

<item 2>
Myanmar
The Rohingya people have consistently faced human rights abuses by the Burmese regime that has refused to acknowledge them as Burmese citizens (despite some of
them having lived in Burma for over three generations)—the Rohingya have been denied Burmese citizenship since the enactment of a 1982 citizenship law. The law
created three categories of citizenship: citizenship, associate citizenship, and naturalised citizenship. Citizenship is given to those who belong to one of the
national races such as Kachin, Kayah (Karenni), Karen, Chin, Burman, Mon, Rakhine, Shan, Kaman, or Zerbadee. Associate citizenship is given to those who cannot
prove their ancestors settled in Myanmar before 1823, but can prove they have one grandparent, or pre-1823 ancestor, who was a citizen of another country, as
well as people who applied for citizenship in 1948 and qualified then by those laws. Naturalized citizenship is only given to those who have at least one parent
with one of these types of Burmese citizenship or can provide "conclusive evidence" that their parents entered and resided in Burma prior to independence in
1948.
</item 2>

<item 3>
Names of Myanmar
The official English name was changed by the country's government from the ``Union of Burma ''to the`` Union of Myanmar'' in 1989, and still later to the
``Republic of the Union of Myanmar '', which since then has been the subject of controversies and mixed incidences of adoption.
</item 3>

<item 4>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 4>

<item 5>
Names of Myanmar
Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional
Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese
script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma
kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological
Department's collection.
</item 5>

<item 6>
Geography of Myanmar
Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along
the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically
located near major Indian Ocean shipping lanes.
</item 6>

<item 7>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 7>

<item 8>
Myanmar
In English, the country is popularly known as either "Burma" or "Myanmar" i/ˈmjɑːnˌmɑːr/. Both these names are derived from the name of the majority Burmese
Bamar ethnic group. Myanmar is considered to be the literary form of the name of the group, while Burma is derived from "Bamar", the colloquial form of the
group's name. Depending on the register used, the pronunciation would be Bama (pronounced: [bəmà]) or Myamah (pronounced: [mjəmà]). The name Burma has been in
use in English since the 18th century.
</item 8>

<item 9>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 9>

<item 10>
Myanmar
Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a
wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It
produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s,
agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
</item 10>
=== END ITEM id=ca4a11be97d9744e ===
