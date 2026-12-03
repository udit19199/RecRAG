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

=== ITEM id=cfd3612a8fec375d ===
Gold sentences and facts:
Sentence 0: Interracial relationships have had a long history in North America and the United States, beginning with the intermixing of European explorers and soldiers, who took native women as companions. After European settlement increased, traders and fur trappers often married or had unions with women of native tribes. In the 17th century, faced with a continuing, critical labor shortage, colonists primarily in the Chesapeake Bay Colony, imported Africans as laborers, sometimes as indentured servants and, increasingly, as slaves. African slaves were also imported into New York and other northern ports by the Dutch and later English. Some African slaves were freed by their masters during these early years.
  Fact 0.0: Interracial relationships have had a long history in North America and the United States.
  Fact 0.1: Interracial relationships began with the intermixing of European explorers and soldiers, who took native women as companions.
  Fact 0.2: After European settlement increased, traders and fur trappers often married or had unions with women of native tribes.
  Fact 0.3: In the 17th century, faced with a continuing, critical labor shortage, colonists primarily in the Chesapeake Bay Colony imported Africans as laborers.
  Fact 0.4: Colonists imported Africans sometimes as indentured servants.
  Fact 0.5: Colonists increasingly imported Africans as slaves.
  Fact 0.6: African slaves were also imported into New York and other northern ports by the Dutch.
  Fact 0.7: African slaves were also imported into New York and other northern ports by the later English.
  Fact 0.8: Some African slaves were freed by their masters during these early years.
Sentence 1: Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330 million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country. Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
  Fact 1.0: The film project was considered one of the biggest and most ambitious film projects ever undertaken.
  Fact 1.1: The film project had an overall budget of $281 million.
  Fact 1.2: Some sources say the film project's budget was $310 - $330 million.
  Fact 1.3: The entire project took eight years.
  Fact 1.4: Filming for all three films was done simultaneously.
  Fact 1.5: Filming for all three films was done entirely in New Zealand.
  Fact 1.6: New Zealand is Jackson's native country.
  Fact 1.7: Each film in the series had special extended editions released on DVD a year after its theatrical release.
  Fact 1.8: The films follow the book's general storyline.
  Fact 1.9: The films omit some of the novel's plot elements.
  Fact 1.10: The films include some additions to and deviations from the source material.
Sentence 2: The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership, and most Māori subsequently became impoverished.
  Fact 2.0: The history of New Zealand dates back at least 700 years.
  Fact 2.1: New Zealand was discovered and settled by Polynesians.
  Fact 2.2: The Polynesians developed a distinct Māori culture centred on kinship links and land.
  Fact 2.3: Dutch navigator Abel Tasman was the first European explorer to sight New Zealand, on 13 December 1642.
  Fact 2.4: The Dutch were the first non-natives to explore and chart New Zealand's coastline.
  Fact 2.5: Captain James Cook reached New Zealand in October 1769 on the first of his three voyages.
  Fact 2.6: Captain James Cook was the first European explorer to circumnavigate and map New Zealand.
  Fact 2.7: From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers.
  Fact 2.8: In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs.
  Fact 2.9: The Treaty of Waitangi brought New Zealand into the British Empire.
  Fact 2.10: The Treaty of Waitangi gave Māori the same rights as British subjects.
  Fact 2.11: There was extensive British settlement throughout the rest of the 19th century.
  Fact 2.12: There was extensive British settlement into the early part of the 20th century.
  Fact 2.13: War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership.
  Fact 2.14: Most Māori subsequently became impoverished.

Retrieved items:
<item 1>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 1>

<item 2>
New York City
New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic and was named New Amsterdam in 1626. The city and its
surroundings came under English control in 1664. New York served as the capital of the United States from 1785 until 1790. It has been the country's largest
city since 1790. The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries and is a
globally recognized symbol of the United States and its democracy.
</item 2>

<item 3>
Harrison New York Temple
The Harrison New York Temple, previously known as the White Plains New York Temple, was a planned temple of The Church of Jesus Christ of Latter-day Saints (LDS
Church) that was to be constructed in Harrison, New York. Construction of the temple was to take place on a 24-acre site purchased by the LDS Church at the
intersection of Interstate 287 and Hutchinson River Parkway. Reportedly, efforts had been underway until 2004, but construction was never started and eventually
suspended. After delays by lawsuits and objections by local officials, this temple was removed from the list on the LDS Church's official temple website soon
after the dedication of the Manhattan New York Temple. Any decision to build a temple on this site would constitute a new announcement.
</item 3>

<item 4>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 4>

<item 5>
Māori migration canoes
According to Te Ara: The Encyclopedia of New Zealand, ``Smith's account went as follows. In 750 AD the Polynesian explorer Kupe discovered an uninhabited New
Zealand. Then in 1000 -- 1100 AD, the Polynesian explorers Toi and Whātonga visited New Zealand, and found it inhabited by a primitive, nomadic people known as
the Moriori. Finally, in 1350 AD a 'great fleet' of seven canoes -- Aotea, Kurahaupō, Mātaatua, Tainui, Tokomaru, Te Arawa and Tākitimu -- all departed from the
Tahitian region at the same time, bringing the people now known as Māori to New Zealand. These were advanced, warlike, agricultural tribes who destroyed the
Moriori. ''
</item 5>

<item 6>
Slender Man (film)
The film was announced in May 2016, and much of the cast signed on a year later. Filming took place in Ayer, Massachusetts in June and July of 2017. Slender Man
was released in the United States on August 10, 2018, by Screen Gems, and received a largely negative reception from critics and audiences alike, being called
``boring ''and`` derivative''.
</item 6>

<item 7>
French colonization of the Americas
In 1718, there were only 700 Europeans in Louisiana. The Mississippi Company arranged for ships to bring 800 more, who landed in Louisiana in 1718, doubling the
European population. John Law encouraged Germans, particularly Germans of the Alsatian region who had recently fallen under French rule, and the Swiss to
emigrate.
</item 7>

<item 8>
Philadelphia
In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence,
although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The
English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter
for Pennsylvania.
</item 8>

<item 9>
Multiracial Americans
Interracial relationships have had a long history in North America and the United States, beginning with the intermixing of European explorers and soldiers, who
took native women as companions. After European settlement increased, traders and fur trappers often married or had unions with women of native tribes. In the
17th century, faced with a continuing, critical labor shortage, colonists primarily in the Chesapeake Bay Colony, imported Africans as laborers, sometimes as
indentured servants and, increasingly, as slaves. African slaves were also imported into New York and other northern ports by the Dutch and later English. Some
African slaves were freed by their masters during these early years.
</item 9>

<item 10>
The Lord of the Rings
The Lord of the Rings is an epic high fantasy novel written by English author and scholar J.R.R. Tolkien. The story began as a sequel to Tolkien's 1937 fantasy
novel The Hobbit, but eventually developed into a much larger work. Written in stages between 1937 and 1949, The Lord of the Rings is one of the best - selling
novels ever written, with over 150 million copies sold.
</item 10>

<item 11>
Banana production in the United States
The first commercial banana farm in the United States was established in Florida, near Silver Lake, in 1876. A number of independent banana farms and cultivars
have been located in a number of areas, reaching as far north as the southern Midwest and Ohio river, where wild banana trees can be found along the banks of
the Ohio at far southern Illinois, Indiana, and Missouri, just north of Kentucky. This region equates roughly with the northernmost terminus of the subtropical
crop - growing region of the US, which ends at about Cincinnati, Ohio, and further east in cities and locations such as Philadelphia, Pennsylvania, New York
City and Long Island in New York, and coastal regions of southern New England. Banana growth further west along this ecological transition line, such as in
central to northern Missouri and northern Kansas / far southern Nebraska is highly dubious and uncertain, due to extreme temperature fluctuations and an
increase in aridity.
</item 11>

<item 12>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 12>

<item 13>
The Groomsmen
The Groomsmen is a 2006 comedy film written and directed by Edward Burns. It opened in New York City and Los Angeles on July 14, 2006. Filming took place at
many locations on City Island, New York.
</item 13>

<item 14>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 14>

<item 15>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 15>

<item 16>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 16>

<item 17>
Pocahontas (1995 film)
Mel Gibson as John Smith, the love interest of Pocahontas. He is the only settler in Jamestown willing to befriend the natives due to his love for Pocahontas
and acceptance of other cultures. John Pomeroy served as the supervising animator for John Smith.
</item 17>

<item 18>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 18>

<item 19>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 19>

<item 20>
History of New Zealand
On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently
taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori
eventually signed.
</item 20>

<item 21>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 21>

<item 22>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 22>

<item 23>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 23>

<item 24>
History of Australia
The first known landing in Australia by Europeans was by Dutch navigator Willem Janszoon in 1606. Twenty - nine other Dutch navigators explored the western and
southern coasts in the 17th century, and dubbed the continent New Holland. Macassan trepangers visited Australia's northern coasts after 1720, possibly earlier.
Other European explorers followed until, in 1770, Lieutenant James Cook charted the east coast of Australia for Great Britain and returned with accounts
favouring colonisation at Botany Bay (now in Sydney), New South Wales.
</item 24>

<item 25>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 25>

<item 26>
List of numbered streets in Manhattan
122nd Street is mentioned in the movie Taxi Driver by main character Travis Bickle as the location where a fellow cab driver is assaulted with a knife. The
street and the surrounding neighborhood of Harlem is then referred to as "Mau Mau Land" by another character named Wizard, slang indicating it is a majority
black area.
</item 26>

<item 27>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
</item 27>

<item 28>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 28>

<item 29>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 29>

<item 30>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 30>

<item 31>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 31>

<item 32>
British Empire
The Caribbean initially provided England's most important and lucrative colonies, but not before several attempts at colonisation failed. An attempt to
establish a colony in Guiana in 1604 lasted only two years, and failed in its main objective to find gold deposits. Colonies in St Lucia (1605) and Grenada
(1609) also rapidly folded, but settlements were successfully established in St. Kitts (1624), Barbados (1627) and Nevis (1628). The colonies soon adopted the
system of sugar plantations successfully used by the Portuguese in Brazil, which depended on slave labour, and—at first—Dutch ships, to sell the slaves and buy
the sugar. To ensure that the increasingly healthy profits of this trade remained in English hands, Parliament decreed in 1651 that only English ships would be
able to ply their trade in English colonies. This led to hostilities with the United Dutch Provinces—a series of Anglo-Dutch Wars—which would eventually
strengthen England's position in the Americas at the expense of the Dutch. In 1655, England annexed the island of Jamaica from the Spanish, and in 1666
succeeded in colonising the Bahamas.
</item 32>

<item 33>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 33>

<item 34>
The Lord of the Rings (film series)
Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330
million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country.
Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's
general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
</item 34>

<item 35>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 35>

<item 36>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 36>

<item 37>
Gollum
Gollum is a fictional character from J. R. R. Tolkien's legendarium. He was introduced in the 1937 fantasy novel "The Hobbit", and became an important character
in its sequel, "The Lord of the Rings". Gollum was a Stoor Hobbit of the River-folk, who lived near the Gladden Fields. Originally known as Sméagol, he was
corrupted by the One Ring and later named Gollum after his habit of making "a horrible swallowing noise in his throat".
</item 37>

<item 38>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 38>

<item 39>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 39>

<item 40>
Huguenots
Individual Huguenots settled at the Cape of Good Hope from as early as 1671 with the arrival of François Villion (Viljoen). The first Huguenot to arrive at the
Cape of Good Hope was however Maria de la Queillerie, wife of commander Jan van Riebeeck (and daughter of a Walloon church minister), who arrived on 6 April
1652 to establish a settlement at what is today Cape Town. The couple left for the Far East ten years later. On 31 December 1687 the first organised group of
Huguenots set sail from the Netherlands to the Dutch East India Company post at the Cape of Good Hope. The largest portion of the Huguenots to settle in the
Cape arrived between 1688 and 1689 in seven ships as part of the organised migration, but quite a few arrived as late as 1700; thereafter, the numbers declined
and only small groups arrived at a time.
</item 40>

<item 41>
Victoria (Australia)
After the founding of the colony of New South Wales in 1788, Australia was divided into an eastern half named New South Wales and a western half named New
Holland, under the administration of the colonial government in Sydney. The first European settlement in the area later known as Victoria was established in
October 1803 under Lieutenant-Governor David Collins at Sullivan Bay on Port Phillip. It consisted of 402 people (5 Government officials, 9 officers of marines,
2 drummers, and 39 privates, 5 soldiers' wives, and a child, 307 convicts, 17 convicts' wives, and 7 children). They had been sent from England in HMS Calcutta
under the command of Captain Daniel Woodriff, principally out of fear that the French, who had been exploring the area, might establish their own settlement and
thereby challenge British rights to the continent.
</item 41>

<item 42>
History of New Zealand
The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on
kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first
non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the
first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors,
missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into
the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the
early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā
(European) ownership, and most Māori subsequently became impoverished.
</item 42>

<item 43>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 43>

<item 44>
Music of The Lord of the Rings film series
The music of The Lord of the Rings film series was composed, orchestrated, conducted and produced by Howard Shore. The scores are often considered to represent
the greatest achievement in the history of film music in terms of length of the score, the size of the staged forces, the unusual instrumentation, the featured
soloists, the multitude of musical styles and the number of leitmotifs used.
</item 44>

<item 45>
New York Rangers
The New York Rangers are a professional ice hockey team based in New York City. They are members of the Metropolitan Division of the Eastern Conference of the
National Hockey League (NHL). The team plays its home games at Madison Square Garden, located in the borough of Manhattan. The Rangers are one of three NHL
franchises in the New York metropolitan area, along with the New Jersey Devils and New York Islanders. The club is also one of the oldest teams in the NHL,
having joined in 1926 as an expansion franchise. They are part of the group of teams referred to as the Original Six, along with the Boston Bruins, Chicago
Blackhawks, Detroit Red Wings, Montreal Canadiens and Toronto Maple Leafs. The Rangers were the first NHL franchise in the United States to win the Stanley Cup,
which they have done four times, most recently in 1993 -- 94.
</item 45>

<item 46>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 46>

<item 47>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 47>

<item 48>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 48>

<item 49>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 49>

<item 50>
The Bronx
Mid-20th century movies set in the Bronx portrayed densely settled, working-class, urban culture. Hollywood films such as From This Day Forward (1946), set in
Highbridge, occasionally delved into Bronx life. Paddy Chayefsky's Academy Award-winning Marty was the most notable examination of working class Bronx life was
also explored by Chayefsky in his 1956 film The Catered Affair, and in the 1993 Robert De Niro/Chazz Palminteri film, A Bronx Tale, Spike Lee's 1999 movie
Summer of Sam, centered in an Italian-American Bronx community, 1994's I Like It Like That that takes place in the predominantly Puerto Rican neighborhood of
the South Bronx, and Doughboys, the story of two Italian-American brothers in danger of losing their bakery thanks to one brother's gambling debts.
</item 50>

<item 51>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 51>

<item 52>
Treebeard
The Ents at the Entmoot decline Merry and Pippin's request for help. Treebeard is carrying the Hobbits through Fangorn Forest when Pippin gets an idea: he asks
Treebeard to carry them toward Isengard, because that is the ``last place ''Saruman would look for them. When Treebeard gets close to the forest's edge, he sees
the devastation wrought by Saruman's Orcs. The trees have all been hacked down to serve as fuel for Saruman's war machines. In anger, Treebeard summons the
other Ents, who emerge from the forest. They attack Isengard and flood it. Treebeard, in addition, sends the Huorns to attack Saruman's Orcs as they retreated
from Helm's Deep. In a deleted scene, Treebeard mentions to the hobbits about the Entwives and how they literally were lost. He also rescues them from a tree
that holds them captive (similar to a scene in the novel of The Fellowship of the Ring, with Tom Bombadil).
</item 52>

<item 53>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 53>

<item 54>
The Lord of the Rings
In 1957, The Lord of the Rings was awarded the International Fantasy Award. Despite its numerous detractors, the publication of the Ace Books and Ballantine
paperbacks helped The Lord of the Rings become immensely popular in the United States in the 1960s. The book has remained so ever since, ranking as one of the
most popular works of fiction of the twentieth century, judged by both sales and reader surveys. In the 2003 ``Big Read ''survey conducted in Britain by the
BBC, The Lord of the Rings was found to be the`` Nation's best - loved book''. In similar 2004 polls both Germany and Australia also found The Lord of the Rings
to be their favourite book. In a 1999 poll of Amazon.com customers, The Lord of the Rings was judged to be their favourite ``book of the millennium ''. The Lord
of the Rings was awarded the Prometheus Hall of Fame Award in 2009.
</item 54>

<item 55>
Treebeard
In Peter Jackson's films The Lord of the Rings: The Two Towers (2002) and The Lord of the Rings: The Return of the King (2003), Treebeard is a combination of a
large animatronic model and a CGI construct; his voice is performed by John Rhys - Davies, who also portrays Gimli. In The Two Towers, Merry and Pippin run into
the Fangorn Forest in an attempt to escape a band of Uruk - hai and orcs that kidnapped them. There, they are pursued by one orc. Treebeard awakens, crushes the
orc, and takes Merry and Pippin to the ``White Wizard ''(later revealed to be a revived Gandalf) to see if they were`` little orcs'' or not. Assured that they
are not orcs, Treebeard keeps the hobbits with him for safety. The Ents at the Entmoot decline Merry and Pippin's request for help.
</item 55>

<item 56>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 56>

<item 57>
Music of The Lord of the Rings film series
The music of The Lord of the Rings film series was composed, orchestrated, conducted and produced by Howard Shore. The scores are often considered to represent
one of the greatest achievements in the history of film music in terms of length of the score, the size of the staged forces, the unusual instrumentation, the
featured soloists, the multitude of musical styles and the number of recurring musical themes used.
</item 57>

<item 58>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 58>

<item 59>
Act Prohibiting Importation of Slaves
The Act Prohibiting Importation of Slaves of 1807 (2 Stat. 426, enacted March 2, 1807) is a United States federal law that stated that no new slaves were
permitted to be imported into the United States. It took effect in 1808, the earliest date permitted by the United States Constitution.
</item 59>

<item 60>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 60>

<item 61>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 61>

<item 62>
Bermuda
Because of its limited land area, Bermuda has had difficulty with over-population. In the first two centuries of settlement, it relied on steady human
emigration to keep the population manageable.[citation needed] Before the American Revolution more than ten thousand Bermudians (over half of the total
population through the years) gradually emigrated, primarily to the Southern United States. As Great Britain displaced Spain as the dominant European imperial
power, it opened up more land for colonial development. A steady trickle of outward migration continued. With seafaring the only real industry in the early
decades, by the end of the 18th century, at least a third of the island's manpower was at sea at any one time.
</item 62>

<item 63>
Huguenots
In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in
France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of
Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun
line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux
of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown
in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased
from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
</item 63>

<item 64>
History of Maryland
The recorded history of Maryland dates back to when Europeans began exploring the area, starting with the Italian / Venetian John Cabot (c. 1450 -- c. 1500),
exploring the coast of the continent of North America for England in 1498. The first European settlements were made in 1634, when the English arrived in
significant numbers and created a permanent colony. Maryland was notable for having been established with religious freedom for Roman Catholics. Like other
colonies of the Chesapeake Bay, its economy was based on tobacco as a commodity crop, cultivated primarily by African slave labor, although many young people
came from Britain as indentured servants in the early years.
</item 64>

<item 65>
British Empire
During his voyage, Cook also visited New Zealand, first discovered by Dutch explorer Abel Tasman in 1642, and claimed the North and South islands for the
British crown in 1769 and 1770 respectively. Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods.
European settlement increased through the early decades of the 19th century, with numerous trading stations established, especially in the North. In 1839, the
New Zealand Company announced plans to buy large tracts of land and establish colonies in New Zealand. On 6 February 1840, Captain William Hobson and around 40
Maori chiefs signed the Treaty of Waitangi. This treaty is considered by many to be New Zealand's founding document, but differing interpretations of the Maori
and English versions of the text have meant that it continues to be a source of dispute.
</item 65>

<item 66>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 66>

<item 67>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 67>

<item 68>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 68>

<item 69>
History of the New York City Subway
The first underground line opened on October 27, 1904, almost 35 years after the opening of the first elevated line in New York City, which became the IRT Ninth
Avenue Line. By the time the first subway opened, the lines had been consolidated into two privately owned systems, the Brooklyn Rapid Transit Company (BRT,
later Brooklyn -- Manhattan Transit Corporation, BMT) and the Interborough Rapid Transit Company (IRT). Many present lines were built under the Dual Contracts,
and after 1913, all lines built for the IRT and most other lines built or improved for the BRT were built by the city and leased to the companies. The first
line of the city - owned and operated Independent Subway System (IND) opened in 1932; this system was intended to compete with the private systems and allow
some of the elevated railways to be torn down. However, it was kept within the core of the city because of the low amount of startup capital provided to the
municipal Board of Transportation by the state. This required it to be run ``at cost '', necessitating fares up to double the five - cent fare popular at the
time.
</item 69>

<item 70>
One Ring
The One Ring was forged by the Dark Lord Sauron during the Second Age to gain dominion over the free peoples of Middle - earth. In disguise as Annatar, or
``Lord of Gifts '', he aided the Elven smiths of Eregion and their leader Celebrimbor in the making of the Rings of Power. He then forged the One Ring himself
in the fires of Mount Doom.
</item 70>

<item 71>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 71>

<item 72>
The Lord of the Rings (film series)
The Lord of the Rings The poster for the series is a montage that features a range of characters and scenes from all three films Directed by Peter Jackson
Produced by Peter Jackson Barrie M. Osborne Fran Walsh Tim Sanders Screenplay by Peter Jackson Fran Walsh Philippa Boyens Stephen Sinclair (The Two Towers)
Based on The Lord of the Rings by J.R.R.
</item 72>

<item 73>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 73>

<item 74>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 74>

<item 75>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 75>

<item 76>
Pirates of the Caribbean (film series)
Film U.S. release date Director (s) Screenwriter (s) Story by Producer (s) Pirates of the Caribbean: The Curse of the Black Pearl July 9, 2003 (2003 - 07 - 09)
Gore Verbinski Ted Elliott & Terry Rossio Ted Elliott, Terry Rossio, Stuart Beattie & Jay Wolpert Jerry Bruckheimer Pirates of the Caribbean: Dead Man's Chest
July 7, 2006 (2006 - 07 - 07) Ted Elliott & Terry Rossio Pirates of the Caribbean: At World's End May 25, 2007 (2007 - 05 - 25) Pirates of the Caribbean: On
Stranger Tides May 20, 2011 (2011 - 05 - 20) Rob Marshall Pirates of the Caribbean: Dead Men Tell No Tales May 26, 2017 (2017 - 05 - 26) Joachim Rønning & Espen
Sandberg Jeff Nathanson Jeff Nathanson & Terry Rossio
</item 76>

<item 77>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 77>

<item 78>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 78>

<item 79>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 79>

<item 80>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 80>

<item 81>
Galadriel
In Peter Jackson's Lord of the Rings trilogy and The Hobbit prequel trilogy, Galadriel is played by Cate Blanchett. In the movies, other than possessing the
Ring Nenya, Galadriel displays an ability to communicate with others telepathically and to assume a radiant and terrifying appearance.
</item 81>

<item 82>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 82>

<item 83>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 83>

<item 84>
Sports in the New York metropolitan area
At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in
Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the
historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York
Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the
ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island,
although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New
Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
</item 84>

<item 85>
Union Mill Complex
The Union Mill Complex, (also Bischoff's Chocolate Factory), is located at the junction of Milton Avenue (NY 50) and Prospect Street in Ballston Spa, New York,
United States. It is a complex of three late 19th-century brick buildings on a 4-acre (1.6 ha) lot, and the ruins of a dam.
</item 85>

<item 86>
History of the New York City Subway
The first underground line opened on October 27, 1904, almost 35 years after the opening of the first elevated line in New York City, which became the IRT Ninth
Avenue Line. By the time the first subway opened, the lines had been consolidated into two privately owned systems, the Brooklyn Rapid Transit Company (BRT,
later Brooklyn -- Manhattan Transit Corporation, BMT) and the Interborough Rapid Transit Company (IRT). Many present lines were built under the Dual Contracts,
and after 1913, all lines built for the IRT and most other lines built or improved for the BRT were built by the city and leased to the companies. The first
line of the city - owned and operated Independent Subway System (IND) opened in 1932; this system was intended to compete with the private systems and allow
some of the elevated railways to be torn down, but kept within the core of the City due to the low amount of startup capital provided to the municipal Board of
Transportation, the later MTA, by the state. This required it to be run ``at cost '', necessitating fares up to double the five - cent fare popular at the time.
</item 86>

<item 87>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 87>

<item 88>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 88>

<item 89>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 89>

<item 90>
Sloat House
The Sloat House is located at the corner of NY 17 and Sterling Avenue in Sloatsburg, New York, United States. It is a stone house, dating to the mid-18th
century, with a frame front addition built in the 1810s.
</item 90>

<item 91>
New Amsterdam
New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the
colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the
island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a
provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.
</item 91>

<item 92>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 92>

<item 93>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 93>

<item 94>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 94>

<item 95>
One Ring
The One Ring is an artefact that appears as the central plot element in J.R.R. Tolkien's The Lord of the Rings (1954 -- 55). It is described in an earlier
story, The Hobbit (1937), as a magic ring of invisibility. In the sequel, The Lord of the Rings, Tolkien ascribes to the Ring a darker character, with
malevolent power going far beyond conferring invisibility: it was created by Sauron the Dark Lord as part of his design to win domination over Middle - earth.
The Lord of the Rings concerns the quest to destroy the Ring to keep Sauron from fulfilling his design.
</item 95>

<item 96>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 96>

<item 97>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 97>

<item 98>
The Lord of the Rings (film series)
The Lord of the Rings is a film series consisting of three high fantasy adventure films directed by Peter Jackson. They are based on the novel The Lord of the
Rings by J.R.R. Tolkien. The films are subtitled The Fellowship of the Ring (2001), The Two Towers (2002) and The Return of the King (2003). They are a New
Zealand - American venture produced by WingNut Films and The Saul Zaentz Company and distributed by New Line Cinema.
</item 98>

<item 99>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 99>

<item 100>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 100>
=== END ITEM id=cfd3612a8fec375d ===
