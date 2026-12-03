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

This file has 2 items.

=== ITEM id=db48b33e4aed41c0 ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 0.5: In 1938, ARC was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966, the company was reorganized to become CBS Records.
  Fact 0.8: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 0.10: Sony Music Entertainment is the world's second largest recorded music company.
  Fact 0.11: Universal Music Group is the world's largest recorded music company.
Sentence 1: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 1.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 1.1: All four bonus songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 1.2: All four bonus songs were marketed by Sony Music Entertainment.
  Fact 1.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 1.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 1.5: 'Yogi Yogi Thaan' is from 'Yogi' and was sung by Blaaze and Neha Bhasin.
  Fact 1.6: The title track from 'Theeradha Vilaiyattu Pillai' was rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 1.7: The four songs were added in their original composition without any variation.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: Gaspar de Portolà's party camped near the present day intersection of Barrington and Ohio Avenues.
  Fact 3.4: Gaspar de Portolà's party camped there on August 3, 1769.
  Fact 3.5: There are two different versions of the naming of the city.
  Fact 3.6: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.7: The feast day of Saint Monica is actually May 4.
  Fact 3.8: Another version says Juan Crespí named the city on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 3.9: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 1>

<item 2>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 2>

<item 3>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 3>

<item 4>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 4>

<item 5>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 5>

<item 6>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 6>

<item 7>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 7>

<item 8>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 8>

<item 9>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 9>

<item 10>
London
London is a leading global city, with strengths in the arts, commerce, education, entertainment, fashion, finance, healthcare, media, professional services,
research and development, tourism, and transport all contributing to its prominence. It is one of the world's leading financial centres and has the fifth-or
sixth-largest metropolitan area GDP in the world depending on measurement.[note 3] London is a world cultural capital. It is the world's most-visited city as
measured by international arrivals and has the world's largest city airport system measured by passenger traffic. London is one of the world's leading
investment destinations, hosting more international retailers and ultra high-net-worth individuals than any other city. London's 43 universities form the
largest concentration of higher education institutes in Europe, and a 2014 report placed it first in the world university rankings. According to the report
London also ranks first in the world in software, multimedia development and design, and shares first position in technology readiness. In 2012, London became
the first city to host the modern Summer Olympic Games three times.
</item 10>
=== END ITEM id=db48b33e4aed41c0 ===

=== ITEM id=93dafa8ad0dbfa9c ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 0.1: The dynasty defeated Siam in 1614.
  Fact 0.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 0.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.4: The Restored Toungoo kings created a legal and political framework.
  Fact 0.5: The basic features of that legal and political framework would continue well into the 19th century.
  Fact 0.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.8: The Restored Toungoo kingdom's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 0.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.10: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 0.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.13: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 1.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 1.5: The Ajuran Empire employed a new coinage which followed the Ottoman pattern.
  Fact 1.6: The Ajuran coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar is also known as Burma.
  Fact 2.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 2.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.4: Myanmar lies to the southeast of the Himalayas.
  Fact 2.5: Myanmar has the Bay of Bengal to its west.
  Fact 2.6: Myanmar has the Andaman Sea to its south.
  Fact 2.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
  Fact 3.0: Tham Non is a cave to the north of Vang Vieng, Laos.
  Fact 3.1: Tham Non is located in close proximity to the Nam Song River.

Retrieved items:
<item 1>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 1>

<item 2>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 2>

<item 3>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 3>

<item 4>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 4>

<item 5>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 5>

<item 6>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 6>

<item 7>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 7>

<item 8>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 8>

<item 9>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 9>

<item 10>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 10>
=== END ITEM id=93dafa8ad0dbfa9c ===
