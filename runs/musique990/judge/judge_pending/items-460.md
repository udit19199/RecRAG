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

=== ITEM id=bedaf1e647d6ad44 ===
Gold sentences and facts:
Sentence 0: Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330 million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country. Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
  Fact 0.0: The film project is considered one of the biggest and most ambitious film projects ever undertaken.
  Fact 0.1: The film project had an overall budget of $281 million.
  Fact 0.2: Some sources say the budget was $310–$330 million.
  Fact 0.3: The entire project took eight years.
  Fact 0.4: The filming for all three films was done simultaneously.
  Fact 0.5: The films were filmed entirely in New Zealand, Jackson's native country.
  Fact 0.6: Each film in the series had special extended editions released on DVD a year after its theatrical release.
  Fact 0.7: The films follow the book's general storyline.
  Fact 0.8: The films omit some of the novel's plot elements.
  Fact 0.9: The films include some additions to and deviations from the source material.
Sentence 1: On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori eventually signed.
  Fact 1.0: On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands.
  Fact 1.1: Copies of the Treaty were subsequently taken around the country to be signed by other chiefs.
  Fact 1.2: A significant number of chiefs refused to sign or were not asked.
  Fact 1.3: In total, more than five hundred Māori eventually signed the Treaty.

Retrieved items:
<item 1>
Galadriel
In Peter Jackson's Lord of the Rings trilogy and The Hobbit prequel trilogy, Galadriel is played by Cate Blanchett. In the movies, other than possessing the
Ring Nenya, Galadriel displays an ability to communicate with others telepathically and to assume a radiant and terrifying appearance.
</item 1>

<item 2>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by Viceroy and Governor - General of India Lord Irwin.
</item 2>

<item 3>
The Lord of the Rings (film series)
The Lord of the Rings is a film series consisting of three high fantasy adventure films directed by Peter Jackson. They are based on the novel The Lord of the
Rings by J.R.R. Tolkien. The films are subtitled The Fellowship of the Ring (2001), The Two Towers (2002) and The Return of the King (2003). They are a New
Zealand - American venture produced by WingNut Films and The Saul Zaentz Company and distributed by New Line Cinema.
</item 3>

<item 4>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 4>

<item 5>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 5>

<item 6>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 6>

<item 7>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 7>

<item 8>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by India's Viceroy Lord Irwin.
</item 8>

<item 9>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 9>

<item 10>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 10>

<item 11>
The Lord of the Rings
In 1957, The Lord of the Rings was awarded the International Fantasy Award. Despite its numerous detractors, the publication of the Ace Books and Ballantine
paperbacks helped The Lord of the Rings become immensely popular in the United States in the 1960s. The book has remained so ever since, ranking as one of the
most popular works of fiction of the twentieth century, judged by both sales and reader surveys. In the 2003 ``Big Read ''survey conducted in Britain by the
BBC, The Lord of the Rings was found to be the`` Nation's best - loved book''. In similar 2004 polls both Germany and Australia also found The Lord of the Rings
to be their favourite book. In a 1999 poll of Amazon.com customers, The Lord of the Rings was judged to be their favourite ``book of the millennium ''. The Lord
of the Rings was awarded the Prometheus Hall of Fame Award in 2009.
</item 11>

<item 12>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 12>

<item 13>
Australia Day
1818 was the 30th anniversary of the founding of the colony, and Governor Lachlan Macquarie chose to acknowledge the day with the first official celebration.
The Governor declared that the day would be a holiday for all government workers, granting each an extra allowance of ``one pound (c. 450g) of fresh meat '',
and ordered a 30 - gun salute at Dawes Point -- one for each year that the colony had existed. This began a tradition that was retained by the Governors that
were to follow.
</item 13>

<item 14>
Dutch Republic
In 1579 a number of the northern provinces of the Low Countries signed the Union of Utrecht, in which they promised to support each other in their defence
against the Spanish army. This was followed in 1581 by the Act of Abjuration, the declaration of independence of the provinces from Philip II.
</item 14>

<item 15>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 15>

<item 16>
Philadelphia
In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence,
although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The
English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter
for Pennsylvania.
</item 16>

<item 17>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 17>

<item 18>
Stirling, New Jersey
Stirling is an unincorporated community located within Long Hill Township in Morris County, New Jersey, United States. The area is served as United States
Postal Service ZIP Code 07980.
</item 18>

<item 19>
Treebeard
In Peter Jackson's films The Lord of the Rings: The Two Towers (2002) and The Lord of the Rings: The Return of the King (2003), Treebeard is a combination of a
large animatronic model and a CGI construct; his voice is performed by John Rhys - Davies, who also portrays Gimli. In The Two Towers, Merry and Pippin run into
the Fangorn Forest in an attempt to escape a band of Uruk - hai and orcs that kidnapped them. There, they are pursued by one orc. Treebeard awakens, crushes the
orc, and takes Merry and Pippin to the ``White Wizard ''(later revealed to be a revived Gandalf) to see if they were`` little orcs'' or not. Assured that they
are not orcs, Treebeard keeps the hobbits with him for safety. The Ents at the Entmoot decline Merry and Pippin's request for help.
</item 19>

<item 20>
British Empire
During his voyage, Cook also visited New Zealand, first discovered by Dutch explorer Abel Tasman in 1642, and claimed the North and South islands for the
British crown in 1769 and 1770 respectively. Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods.
European settlement increased through the early decades of the 19th century, with numerous trading stations established, especially in the North. In 1839, the
New Zealand Company announced plans to buy large tracts of land and establish colonies in New Zealand. On 6 February 1840, Captain William Hobson and around 40
Maori chiefs signed the Treaty of Waitangi. This treaty is considered by many to be New Zealand's founding document, but differing interpretations of the Maori
and English versions of the text have meant that it continues to be a source of dispute.
</item 20>

<item 21>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 21>

<item 22>
Music of The Lord of the Rings film series
The music of The Lord of the Rings film series was composed, orchestrated, conducted and produced by Howard Shore. The scores are often considered to represent
the greatest achievement in the history of film music in terms of length of the score, the size of the staged forces, the unusual instrumentation, the featured
soloists, the multitude of musical styles and the number of leitmotifs used.
</item 22>

<item 23>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 23>

<item 24>
Fire Over England
Fire Over England (aka Gloriana) is a 1937 London Film Productions film drama, notable for providing the first pairing of Laurence Olivier and Vivien Leigh. It
was directed by William K. Howard and written by Clemence Dane from the novel "Fire Over England" by AEW Mason. Leigh's performance in the film helped to
convince David O. Selznick to cast her as Scarlett O'Hara in his production of "Gone with the Wind". The film is an historical drama set during the reign of
Elizabeth I focusing on England's victory over the Spanish Armada.
</item 24>

<item 25>
Lake District
The Lake District, also known as the Lakes or Lakeland, is a mountainous region in North West England. A popular holiday destination, it is famous for its
lakes, forests and mountains (or fells) and its associations with the early 19th century writings of William Wordsworth and the other Lake Poets, Beatrix
Potter, and John Ruskin. A National Park was established in 1951 and, following a minor extension in 2016, now covers an area of approximately 2,362 square
kilometres. It was designated as a UNESCO World Heritage Site in 2017.
</item 25>

<item 26>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 26>

<item 27>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 27>

<item 28>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 28>

<item 29>
Australia Day
The meaning and significance of Australia Day has evolved over time. Unofficially, or historically, the date has also been variously named ``Anniversary Day
'',`` Foundation Day'', and ``ANA Day ''. 26 January 1788 marked the proclamation of British sovereignty over the eastern seaboard of Australia (then known as
New Holland). Although it was not known as Australia Day until over a century later, records of celebrations on 26 January date back to 1808, with the first
official celebration of the formation of New South Wales held in 1818. On New Year's Day 1901, the British colonies of Australia formed a federation, marking
the birth of modern Australia. A national day of unity and celebration was looked for. It was not until 1935 that all Australian states and territories adopted
use of the term`` Australia Day'' to mark the date, and not until 1994 that the date was consistently marked by a public holiday on that day by all states and
territories.
</item 29>

<item 30>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 30>

<item 31>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 31>

<item 32>
The Kingdom of the Fairies
The Kingdom of the Fairies (), initially released in the United States as Fairyland, or the Kingdom of the Fairies and in Great Britain as The Wonders of the
Deep, or Kingdom of the Fairies, is a 1903 French silent film directed by Georges Méliès.
</item 32>

<item 33>
Szlachta
On 3 May 1505 King Alexander I Jagiellon granted the Act of "Nihil novi nisi commune consensu" (Latin: "I accept nothing new except by common consent"). This
forbade the king to pass any new law without the consent of the representatives of the nobility, in Sejm and Senat assembled, and thus greatly strengthened the
nobility's political position. Basically, this act transferred legislative power from the king to the Sejm. This date commonly marks the beginning of the First
Rzeczpospolita, the period of a szlachta-run "Commonwealth".
</item 33>

<item 34>
Fort Delaware State Park
Fort Delaware State Park is a Delaware state park on Pea Patch Island in New Castle County, Delaware, in the United States. A fortress was built on Pea Patch
Island by the United States Army in 1815, near the conclusion of the War of 1812, to protect the harbors of Wilmington, Delaware and Philadelphia, Pennsylvania.
The fort was burned and rebuilt in the years prior to the American Civil War, and soon after the start of the war the fort was converted to a Prisoner of War
camp. Fort Delaware continued to protect the mouth of the Delaware River through World War I and II. Pea Patch Island and Fort Delaware was declared surplus
land by the United States Department of Defense in 1945.
</item 34>

<item 35>
History of New Zealand
The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on
kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first
non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the
first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors,
missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into
the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the
early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā
(European) ownership, and most Māori subsequently became impoverished.
</item 35>

<item 36>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 36>

<item 37>
New York City
New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic and was named New Amsterdam in 1626. The city and its
surroundings came under English control in 1664. New York served as the capital of the United States from 1785 until 1790. It has been the country's largest
city since 1790. The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries and is a
globally recognized symbol of the United States and its democracy.
</item 37>

<item 38>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 38>

<item 39>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 39>

<item 40>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 40>

<item 41>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 41>

<item 42>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 42>

<item 43>
Treebeard
The Ents at the Entmoot decline Merry and Pippin's request for help. Treebeard is carrying the Hobbits through Fangorn Forest when Pippin gets an idea: he asks
Treebeard to carry them toward Isengard, because that is the ``last place ''Saruman would look for them. When Treebeard gets close to the forest's edge, he sees
the devastation wrought by Saruman's Orcs. The trees have all been hacked down to serve as fuel for Saruman's war machines. In anger, Treebeard summons the
other Ents, who emerge from the forest. They attack Isengard and flood it. Treebeard, in addition, sends the Huorns to attack Saruman's Orcs as they retreated
from Helm's Deep. In a deleted scene, Treebeard mentions to the hobbits about the Entwives and how they literally were lost. He also rescues them from a tree
that holds them captive (similar to a scene in the novel of The Fellowship of the Ring, with Tom Bombadil).
</item 43>

<item 44>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 44>

<item 45>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 45>

<item 46>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
</item 46>

<item 47>
The Road to El Dorado
The Road to El Dorado is a 2000 American animated adventure musical fantasy comedy film produced by DreamWorks Animation. It was directed by Eric ``Bibo
''Bergeron and Don Paul; Will Finn and David Silverman directed additional sequences. The film stars Kevin Kline, Kenneth Branagh, Armand Assante, Jim Cummings,
Edward James Olmos, Tobin Bell and Rosie Perez. The soundtrack features songs by Elton John and Tim Rice (the Oscar winning songwriting team of Disney's The
Lion King), as well as composers Hans Zimmer and John Powell.
</item 47>

<item 48>
Estonia
The capital of Danish Estonia (Danish: Hertugdømmet Estland) was Reval (Tallinn), founded at the place of Lyndanisse after the invasion of 1219. The Danes built
the fortress of Castrum Danorum at Toompea Hill. Estonians still call their capital "Tallinn", which according to legend derives from Taani linna (meaning
Danish town or castle). Reval was granted Lübeck city rights (1248) and joined the Hanseatic League. Even today, Danish influence can be seen in heraldic
symbols. The Danish cross is on the city of Tallinn's coat of arms, and Estonia's coat of arms displays three lions similar to those found on the Danish coat of
arms.
</item 48>

<item 49>
History of New Zealand
On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently
taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori
eventually signed.
</item 49>

<item 50>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 50>

<item 51>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 51>

<item 52>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 52>

<item 53>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 53>

<item 54>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 54>

<item 55>
Swedish Livonia
Swedish Livonia () was a dominion of the Swedish Empire from 1629 until 1721. The territory, which constituted the southern part of modern Estonia (including
the island of Ösel ceded by Denmark after the Treaty of Brömsebro) and the northern part of modern Latvia (the Vidzeme region), represented the conquest of the
major part of the Polish-Lithuanian Duchy of Livonia during the 1600–1629 Polish-Swedish War. Parts of Livonia and the city of Riga were under Swedish control
as early as 1621 and the situation was formalized in Truce of Altmark 1629, but the whole territory was not ceded formally until the Treaty of Oliva in 1660.
The minority part of the Wenden Voivodeship retained by the Polish–Lithuanian Commonwealth was renamed the Inflanty Voivodeship (""Livonian Principality""),
which today corresponds to the Latgale region of Latvia.
</item 55>

<item 56>
United States Bill of Rights
United States Bill of Rights United States Bill of Rights Created September 25, 1789 Ratified December 15, 1791 Location National Archives Author (s) James
Madison
</item 56>

<item 57>
The Lego Batman Movie
The Lego Batman Movie premiered in Dublin, Ireland on January 29, 2017, and was released in the United States on February 10, 2017. Internationally, the film
was released in 3D, RealD 3D, Dolby Cinema, and IMAX 3D and Premium Theaters Cinemark XD, RPX, AMC Prime, Ultrascreen and BigD. The film received positive
reviews from critics, who praised its animation, vocal performances, musical score, visual style and humor and grossed $312 million worldwide.
</item 57>

<item 58>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 58>

<item 59>
Philadelphia
Philadelphia is home to many national historical sites that relate to the founding of the United States. Independence National Historical Park is the center of
these historical landmarks being one of the country's 22 UNESCO World Heritage Sites. Independence Hall, where the Declaration of Independence was signed, and
the Liberty Bell are the city's most famous attractions. Other historic sites include homes for Edgar Allan Poe, Betsy Ross, and Thaddeus Kosciuszko, early
government buildings like the First and Second Banks of the United States, Fort Mifflin, and the Gloria Dei (Old Swedes') Church. Philadelphia alone has 67
National Historic Landmarks, the third most of any city in the country.
</item 59>

<item 60>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 60>

<item 61>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 61>

<item 62>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 62>

<item 63>
Near the Rainbow's End
Near the Rainbow's End is a 1930 American western directed by J. P. McGowan for Tiffany Productions. The film stars Bob Steele in his talking picture debut as a
singing cowboy, Lafe McKee and Al Ferguson and was commercially released in the United States on 10 June 1930.
</item 63>

<item 64>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 64>

<item 65>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 65>

<item 66>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 66>

<item 67>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 67>

<item 68>
Texas Declaration of Independence
Texas Declaration of Independence 1836 facsimile of the Texas Declaration of Independence Created March 2, 1836 Ratified March 3, 1836 Location Engrossed copy:
Texas State Library and Archives Commission Signatories 60 delegates to the Consultation Purpose To announce and explain separation from Mexico
</item 68>

<item 69>
21 Days
With Vivien Leigh's star turn due to her performance as Scarlett O'Hara in "Gone with the Wind" (1939), Korda shelved "21 Days" for two years before releasing
it to Columbia Pictures. Bosley Crowther in his review for "The New York Times", said, "True, it is no deathless drama—is little more than a cultivated
penny-thriller, in fact—and Miss Leigh, as the party of the second part, is required to devote her charm and talents to nothing more constructive than making
the apparently inevitable parting from poor Mr. Olivier seem exceedingly painful, indeed. But it is a highly charged "meller," rigid throughout with suspense
and nicely laced with much tender emotion."
</item 69>

<item 70>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 70>

<item 71>
The Birth of a Nation (2016 film)
In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent
months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used
the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great
Debaters.
</item 71>

<item 72>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 72>

<item 73>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 73>

<item 74>
The Lord of the Rings
The Lord of the Rings is an epic high fantasy novel written by English author and scholar J.R.R. Tolkien. The story began as a sequel to Tolkien's 1937 fantasy
novel The Hobbit, but eventually developed into a much larger work. Written in stages between 1937 and 1949, The Lord of the Rings is one of the best - selling
novels ever written, with over 150 million copies sold.
</item 74>

<item 75>
The Lord of the Rings (film series)
The Lord of the Rings The poster for the series is a montage that features a range of characters and scenes from all three films Directed by Peter Jackson
Produced by Peter Jackson Barrie M. Osborne Fran Walsh Tim Sanders Screenplay by Peter Jackson Fran Walsh Philippa Boyens Stephen Sinclair (The Two Towers)
Based on The Lord of the Rings by J.R.R.
</item 75>

<item 76>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 76>

<item 77>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 77>

<item 78>
Star of David
The flag of Israel, depicting a blue Star of David on a white background, between two horizontal blue stripes was adopted on October 28, 1948, five months after
the country's establishment. The origins of the flag's design date from the First Zionist Congress in 1897; the flag has subsequently been known as the ``flag
of Zion ''.
</item 78>

<item 79>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 79>

<item 80>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 80>

<item 81>
Mayflower Compact
In the name of God, Amen. We, whose names are underwritten, the loyal subjects of our dread Sovereign Lord King James, by the Grace of God, of Great Britain,
France, and Ireland, King, defender of the Faith, etc.
</item 81>

<item 82>
The Hobbit
The Hobbit, or There and Back Again is a children's fantasy novel by English author J. R. R. Tolkien. It was published on 21 September 1937 to wide critical
acclaim, being nominated for the Carnegie Medal and awarded a prize from the "New York Herald Tribune" for best juvenile fiction. The book remains popular and
is recognized as a classic in children's literature.
</item 82>

<item 83>
One Ring
The One Ring was forged by the Dark Lord Sauron during the Second Age to gain dominion over the free peoples of Middle - earth. In disguise as Annatar, or
``Lord of Gifts '', he aided the Elven smiths of Eregion and their leader Celebrimbor in the making of the Rings of Power. He then forged the One Ring himself
in the fires of Mount Doom.
</item 83>

<item 84>
Flag of New Zealand
New Zealand Use National flag and state ensign Proportion 1: 2 Adopted 24 March 1902 In use since 1869 Design A Blue Ensign with the Southern Cross of four
white - edged red five - pointed stars centered on the outer half of the flag.
</item 84>

<item 85>
Gollum
Gollum is a fictional character from J. R. R. Tolkien's legendarium. He was introduced in the 1937 fantasy novel "The Hobbit", and became an important character
in its sequel, "The Lord of the Rings". Gollum was a Stoor Hobbit of the River-folk, who lived near the Gladden Fields. Originally known as Sméagol, he was
corrupted by the One Ring and later named Gollum after his habit of making "a horrible swallowing noise in his throat".
</item 85>

<item 86>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 86>

<item 87>
06/05
06/05, called "May 6th" in English-speaking countries, is a Dutch 2004 film directed by Theo van Gogh, based on the novel "De Zesde Mei" by Tomas Ross.
</item 87>

<item 88>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 88>

<item 89>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 89>

<item 90>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 90>

<item 91>
Kingdom of Hungary
The Kingdom of Hungary was a monarchy in Central Europe that existed from the Middle Ages into the 20th century (1000–1946 with the exception of 1918–1920). The
Principality of Hungary emerged as a Christian kingdom upon the coronation of the first king Stephen I at Esztergom around the year 1000; his family (the Árpád
dynasty) led the monarchy for 300 years. By the 12th century, the kingdom became a European middle power within the Western world.
</item 91>

<item 92>
Music of The Lord of the Rings film series
The music of The Lord of the Rings film series was composed, orchestrated, conducted and produced by Howard Shore. The scores are often considered to represent
one of the greatest achievements in the history of film music in terms of length of the score, the size of the staged forces, the unusual instrumentation, the
featured soloists, the multitude of musical styles and the number of recurring musical themes used.
</item 92>

<item 93>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 93>

<item 94>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 94>

<item 95>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 95>

<item 96>
One Ring
The One Ring is an artefact that appears as the central plot element in J.R.R. Tolkien's The Lord of the Rings (1954 -- 55). It is described in an earlier
story, The Hobbit (1937), as a magic ring of invisibility. In the sequel, The Lord of the Rings, Tolkien ascribes to the Ring a darker character, with
malevolent power going far beyond conferring invisibility: it was created by Sauron the Dark Lord as part of his design to win domination over Middle - earth.
The Lord of the Rings concerns the quest to destroy the Ring to keep Sauron from fulfilling his design.
</item 96>

<item 97>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 97>

<item 98>
Portugal
The land within the borders of current Portugal has been continuously settled and fought over since prehistoric times. The Celts and the Romans were followed by
the Visigothic and the Suebi Germanic peoples, who were themselves later invaded by the Moors. These Muslim peoples were eventually expelled during the
Christian Reconquista of the peninsula. By 1139, Portugal had established itself as a kingdom independent from León. In the 15th and 16th centuries, as the
result of pioneering the Age of Discovery, Portugal expanded Western influence and established the first global empire, becoming one of the world's major
economic, political and military powers.
</item 98>

<item 99>
The Lord of the Rings (film series)
Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330
million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country.
Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's
general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
</item 99>

<item 100>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 100>
=== END ITEM id=bedaf1e647d6ad44 ===
