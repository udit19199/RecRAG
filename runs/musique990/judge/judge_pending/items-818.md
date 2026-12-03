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

=== ITEM id=0c2ff0905e903039 ===
Gold sentences and facts:
Sentence 0: During his voyage, Cook also visited New Zealand, first discovered by Dutch explorer Abel Tasman in 1642, and claimed the North and South islands for the British crown in 1769 and 1770 respectively. Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods. European settlement increased through the early decades of the 19th century, with numerous trading stations established, especially in the North. In 1839, the New Zealand Company announced plans to buy large tracts of land and establish colonies in New Zealand. On 6 February 1840, Captain William Hobson and around 40 Maori chiefs signed the Treaty of Waitangi. This treaty is considered by many to be New Zealand's founding document, but differing interpretations of the Maori and English versions of the text have meant that it continues to be a source of dispute.
  Fact 0.0: During his voyage, Cook also visited New Zealand.
  Fact 0.1: New Zealand was first discovered by Dutch explorer Abel Tasman in 1642.
  Fact 0.2: Cook claimed the North island and the South island for the British crown in 1769 and 1770 respectively.
  Fact 0.3: Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods.
  Fact 0.4: European settlement increased through the early decades of the 19th century.
  Fact 0.5: Numerous trading stations were established, especially in the North.
  Fact 0.6: In 1839, the New Zealand Company announced plans to buy large tracts of land.
  Fact 0.7: In 1839, the New Zealand Company announced plans to establish colonies in New Zealand.
  Fact 0.8: On 6 February 1840, Captain William Hobson and around 40 Maori chiefs signed the Treaty of Waitangi.
  Fact 0.9: The Treaty of Waitangi is considered by many to be New Zealand's founding document.
  Fact 0.10: Differing interpretations of the Maori and English versions of the treaty text have meant that the treaty continues to be a source of dispute.
Sentence 1: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 1.0: Thirty nations sent competitors.
  Fact 1.1: Thirty was the highest number of participants at a Winter Games.
  Fact 1.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 1.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 1.4: Australia returned after a 16-year absence.
  Fact 1.5: Germany returned after a 16-year absence.
  Fact 1.6: Japan returned after a 16-year absence.
  Fact 1.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 1.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 1.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 2: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 2.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 2.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 3: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 3.0: The Book Thief is a 2013 World War II war drama film.
  Fact 3.1: The Book Thief was directed by Brian Percival.
  Fact 3.2: The Book Thief stars Geoffrey Rush.
  Fact 3.3: The Book Thief stars Emily Watson.
  Fact 3.4: The Book Thief stars Sophie Nélisse.
  Fact 3.5: The film is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 3.6: The film was adapted by Michael Petroni.
  Fact 3.7: The film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 3.8: The girl is taught to read by her kind-hearted foster father.
  Fact 3.9: The girl begins 'borrowing' books.
  Fact 3.10: The girl shares the books she borrows with the Jewish refugee being sheltered by her foster parents in their home.
  Fact 3.11: The film features a musical score by Oscar-winning composer John Williams.

Retrieved items:
<item 1>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 1>

<item 2>
Zeevang
Zeevang () is a former municipality in northwestern Netherlands, in the province of North Holland. Since 2016, Zeevang has been part of the municipality of
Edam-Volendam.
</item 2>

<item 3>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 3>

<item 4>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 4>

<item 5>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 5>

<item 6>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 6>

<item 7>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 7>

<item 8>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 8>

<item 9>
Holluschickie Bay
Holluschickie Bay () is a bay on the west coast of James Ross Island, Antarctica, entered between Matkah Point and Kotick Point. It was probably first seen by
Otto Nordenskiöld in 1903. The bay was surveyed by the Falkland Islands Dependencies Survey (FIDS) in 1945; the name arose during a subsequent visit by a FIDS
party in 1952, when a large number of young seals was observed near the mouth of the bay, after the word used for the young seals in Rudyard Kipling's story
"The White Seal" in "The Jungle Book".
</item 9>

<item 10>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 10>

<item 11>
New York City
New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic and was named New Amsterdam in 1626. The city and its
surroundings came under English control in 1664. New York served as the capital of the United States from 1785 until 1790. It has been the country's largest
city since 1790. The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries and is a
globally recognized symbol of the United States and its democracy.
</item 11>

<item 12>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 12>

<item 13>
Thomas Karsten
Raised in a well-educated family, young Thomas Karsten developed progressive and liberal ideas. His father was a professor in philosophy and a university
vice-chancellor, while his sister was the first woman in the Netherlands to study chemistry. Thomas Karsten enrolled at the Delft Polytechnische School
(precursor of the Delft University of Technology) in the Netherlands and initially studied mechanical engineering, before changing to structural engineering
following major institutional reforms to the school. Karsten was not among the leaders in his study, but he graduated from a faculty that had only produced
between 3 and 10 graduates until 1920.
</item 13>

<item 14>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 14>

<item 15>
Dutch Republic
The Republic of the United Provinces lasted until a series of republican revolutions in 1783–1795 created the Batavian Republic. During this period, republican
forces took several major cities of the Netherlands. After initially fleeing, the monarchist forces came back with British, Austrian, and Prussian troops and
retook the Netherlands. The republican forces fled to France, but then successfully re-invaded alongside the army of the French republic. After the French
Republic became the French Empire under Napoleon, the Batavian Republic was replaced by the Napoleonic Kingdom of Holland.
</item 15>

<item 16>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 16>

<item 17>
Gaston de Gerlache
Gaston de Gerlache was the son of Adrien de Gerlache and followed in the tracks of his father by leading the second Belgian expedition to Antarctica in
1957–1958, 60 years after his father led the 1897–1899 Belgian Antarctic Expedition with the ship Belgica.
</item 17>

<item 18>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 18>

<item 19>
Johannes van Dam
Johannes van Dam (Amsterdam 9 October 1946 - Amsterdam 18 September 2013) was a Dutch journalist and the country's best-known writer on food. Van Dam wrote a
regular column on food for the national daily "Het Parool" for almost 25 years.
</item 19>

<item 20>
Herbesthal railway station
Herbesthal railway station was the Prussian/German frontier station on the main railway from Germany into Belgium between 1843 and 1920. It opened to rail
traffic on 15 October 1843, and was thereby the oldest railway station frontier crossing in the world. It lost its border status on 10 January 1920, however, as
a result of changes mandated in the Treaty of Versailles, which left Herbesthal more than 10 km (6 miles) inside Belgium.
</item 20>

<item 21>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 21>

<item 22>
Huguenots
Stadtholder William III of Orange, who later became King of England, emerged as the strongest opponent of king Louis XIV after the French attacked the Dutch
Republic in 1672. William formed the League of Augsburg as a coalition to oppose Louis and the French state. Consequently, many Huguenots considered the wealthy
and Calvinist Dutch Republic, which led the opposition to Louis XIV, as the most attractive country for exile after the revocation of the Edict of Nantes. They
also found many French-speaking Calvinist churches there.
</item 22>

<item 23>
Gelukkig zijn
"Gelukkig zijn" (translated: "Being happy", English version: "Could It Be Happiness") was the Belgian entry at the Eurovision Song Contest 1975, performed in
Dutch and English by Ann Christy. When performing the song at Eurovision in Stockholm, Christy sang the first verse and chorus in Dutch and the rest in English.
</item 23>

<item 24>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 24>

<item 25>
History of New Zealand
The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on
kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first
non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the
first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors,
missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into
the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the
early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā
(European) ownership, and most Māori subsequently became impoverished.
</item 25>

<item 26>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 26>

<item 27>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 27>

<item 28>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 28>

<item 29>
The Land of Stories
The Land of Stories is a series of children's fiction, adventure and fantasy books written by American author, actor and singer Chris Colfer. The first book,
The Wishing Spell, was released on July 17, 2012. The sixth and final book was published in July 2017. The books are described by Colfer as a ``modern day fairy
tale '', following twins Alex and Conner Bailey as they fall from the real world into a world full of fairy tales they have only ever read about before and
discover there is more to this world than meets the eye.
</item 29>

<item 30>
Rhine
The Rhine is the longest river in Germany. It is here that the Rhine encounters some more of its main tributaries, such as the Neckar, the Main and, later, the
Moselle, which contributes an average discharge of more than 300 m3/s (11,000 cu ft/s). Northeastern France drains to the Rhine via the Moselle; smaller rivers
drain the Vosges and Jura Mountains uplands. Most of Luxembourg and a very small part of Belgium also drain to the Rhine via the Moselle. As it approaches the
Dutch border, the Rhine has an annual mean discharge of 2,290 m3/s (81,000 cu ft/s) and an average width of 400 m (1,300 ft).
</item 30>

<item 31>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 31>

<item 32>
Kornelis Heiko Miskotte
Kornelis Heiko Miskotte (September 23, 1894 in Utrecht – August 31, 1976 in Voorst) was a Dutch Protestant theologian and a representative of dialectical
theology.
</item 32>

<item 33>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 33>

<item 34>
The Diary of a Young Girl
The Diary of a Young Girl, also known as The Diary of Anne Frank, is a book of the writings from the Dutch language diary kept by Anne Frank while she was in
hiding for two years with her family during the Nazi occupation of the Netherlands. The family was apprehended in 1944, and Anne Frank died of typhus in the
Bergen - Belsen concentration camp in 1945. The diary was retrieved by Miep Gies, who gave it to Anne's father, Otto Frank, the family's only known survivor,
just after the war was over. The diary has since been published in more than 60 languages.
</item 34>

<item 35>
Schermer
Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref.
Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
</item 35>

<item 36>
Adolf Rudnicki
Adolf Rudnicki, born Aron Hirschhorn (February 19, 1912, Warsaw − November 14, 1990, Warsaw) was a Polish author and essayist, best known for his works about
The Holocaust and the Jewish resistance in Poland during World War II.
</item 36>

<item 37>
Pirate Party (Belgium)
The Pirate Party of Belgium (, ) is a political party in Belgium. Based on the model of the Swedish Pirate Party, it supports reform of copyright law, the
abolition of patents, and respect for privacy. It was a founding member of Pirate Parties International.
</item 37>

<item 38>
Bridge of Scarlet Leaves
Bridge of Scarlet Leaves is a 2012 novel by Kristina McMorris, set during the Japanese American internment of World War II. McMorris has stated that she was
inspired to write the book due to her own mixed heritage and decided to call the book "Bridge of Scarlet Leaves" after reading a Japanese haiku.
</item 38>

<item 39>
Tony Mulder
He was born in Rotterdam in 1955, and his family emigrated to Australia in 1957. He studied political science at the University of Tasmania.
</item 39>

<item 40>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 40>

<item 41>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 41>

<item 42>
Battle of the Slaak
The naval Battle of the Slaak (12 and 13 September 1631) was a Dutch victory during the Eighty Years' War. The Dutch prevented the Spanish army from dividing
the Dutch United Provinces in two.
</item 42>

<item 43>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 43>

<item 44>
New Amsterdam
New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the
colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the
island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a
provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.
</item 44>

<item 45>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 45>

<item 46>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 46>

<item 47>
Dutch Reformed Church
The Dutch Reformed Church (in Dutch: Nederlandse Hervormde Kerk or NHK) was the largest Christian denomination in the Netherlands from the onset of the
Protestant Reformation until 1930. It was the foremost Protestant denomination, and -- since 1892 -- one of the two major Reformed denominations along with the
Reformed Churches in the Netherlands.
</item 47>

<item 48>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 48>

<item 49>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 49>

<item 50>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 50>

<item 51>
Dutch language
Dutch dialects and regional languages are not spoken as often as they used to be. Recent research by Geert Driessen shows that the use of dialects and regional
languages among both Dutch adults and youth is in heavy decline. In 1995, 27 percent of the Dutch adult population spoke a dialect or regional language on a
regular basis, while in 2011 this was no more than 11 percent. In 1995, 12 percent of the primary school aged children spoke a dialect or regional language,
while in 2011 this had declined to 4 percent. Of the three officially recognized regional languages Limburgish is spoken most (in 2011 among adults 54%, among
children 31%) and Dutch Low Saxon least (adults 15%, children 1%); Frisian occupies a middle position (adults 44%, children 22%).
</item 51>

<item 52>
The Coffee Trader
The Coffee Trader is a historical novel by David Liss, set in 17th-century Amsterdam. The story revolves around the activities of commodity trader Miguel
Lienzo, who is a Jewish refugee from the Portuguese Inquisition. Recovering from near financial ruin, he embarks on a coffee trading scheme with a Dutch woman,
kept secret because it is forbidden by his community council. Miguel navigates the social structures of the Amsterdam business world, the politics of the
council, and the plots of competitors bringing this new import to Europe.
</item 52>

<item 53>
Party for the Netherlands
Party for the Netherlands () (PVN) is a Dutch right-wing Fortuynist political party founded in August 2006 by Hilbrand Nawijn, a member of the Dutch House of
Representatives.
</item 53>

<item 54>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 54>

<item 55>
Lodewijk Asscher
Asscher worked as a researcher at the University of Amsterdam from 1996 until 2002. He was elected as a Municipal councillor of Amsterdam on 8 March 2002, he
became the Parliamentary leader of the Labour Party in the Municipal council on 3 April 2004. He worked as a associate professor of Intellectual property law at
the University of Amsterdam from 1 May 2002 until 1 May 2006. Asscher was the Lijsttrekker (top candidate) for the Labour Party in the 2006 municipal election
and became Deputy Mayor and Alderman on 26 April 2006. Following the resignation of Mayor of Amsterdam Job Cohen to run for the Labour Party leadership for the
election of 2010, Asscher as Deputy Mayor served as acting Mayor of Amsterdam from 12 March 2010 until 7 July 2010. After the election of 2012 Asscher was
appointed as Deputy Prime Minister and Minister of Social Affairs and Employment in the Cabinet Rutte II, serving from 5 November 2012 until 26 October 2017.
</item 55>

<item 56>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 56>

<item 57>
Dutch Republic
In 1579 a number of the northern provinces of the Low Countries signed the Union of Utrecht, in which they promised to support each other in their defence
against the Spanish army. This was followed in 1581 by the Act of Abjuration, the declaration of independence of the provinces from Philip II.
</item 57>

<item 58>
The Bone People
The Bone People (styled by the writer and in some editions as the bone people) is a Booker Prize-winning 1984 novel by New Zealand writer Keri Hulme.
</item 58>

<item 59>
Liechtenstein
Liechtenstein is bordered by Switzerland to the west and south and Austria to the east and north. It is Europe's fourth-smallest country, with an area of just
over 160 square kilometres (62 square miles)  and a population of 37,877. Divided into 11 municipalities, its capital is Vaduz, and its largest municipality is
Schaan. It is also the smallest country to border two countries.Economically, Liechtenstein has one of the highest gross domestic products per person in the
world when adjusted for purchasing power parity. It was once known as a billionaire tax haven, but is no longer on any blacklists of uncooperative tax haven
countries (see taxation section).
</item 59>

<item 60>
Frederick de Houtman
Frederick de Houtman (1571 – 21 October 1627), or Frederik de Houtman, was a Dutch explorer who sailed along the Western coast of Australia en route to Batavia,
known today as Jakarta in Indonesia. He made observations of the southern stars and possibly contributed to the creation of 12 new southern constellations.
</item 60>

<item 61>
Henry William Stiegel
Stiegel was the eldest of six children born to John Frederick and Dorothea Elizabeth Stiegel in the Free Imperial City of Cologne. He immigrated to British
North America in 1750 with his mother and younger brother, Anthony (his father and other siblings had died). The Stiegels sailed on a ship known as the "Nancy",
and arrived in Philadelphia, Pennsylvania on August 31, 1750.
</item 61>

<item 62>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 62>

<item 63>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 63>

<item 64>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 64>

<item 65>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 65>

<item 66>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 66>

<item 67>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 67>

<item 68>
Michel de Klerk
Michel de Klerk (24 November 1884, Amsterdam – 24 November 1923, Amsterdam) was a Dutch architect. Born to a Jewish family, he was one of the founding
architects of the movement Amsterdam School (Expressionist architecture). Early in his career he worked for other architects, including Eduard Cuypers. For a
while, he also employed the Indonesian-born Liem Bwan Tjie, who would later become his country's pioneering proponent of the Amsterdam School and modern
architecture. Of his many outstanding designs, very few have actually been built. One of his finest completed buildings is 'Het Schip' (The Ship) in the
Amsterdam district of Spaarndammerbuurt.
</item 68>

<item 69>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 69>

<item 70>
Philadelphia
In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence,
although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The
English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter
for Pennsylvania.
</item 70>

<item 71>
Ton Masseurs
Ton Masseurs (born 7 December 1947, in Kaatsheuvel, the Netherlands) is a Dutch guitarist noted as one of the first pedal steel guitar players in Europe. He was
the lead guitar/steel guitar player, and a founding member, of the Dutch Country and Western band The Tumbleweeds, who had a number one hit with their version
of the Merle Haggard song "Somewhere Between" (1975). Masseurs was the band's musical leader and producer.
</item 71>

<item 72>
Huguenots
Some Huguenots fought in the Low Countries alongside the Dutch against Spain during the first years of the Dutch Revolt (1568–1609). The Dutch Republic rapidly
became a destination for Huguenot exiles. Early ties were already visible in the "Apologie" of William the Silent, condemning the Spanish Inquisition, which was
written by his court minister, the Huguenot Pierre L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny,
married William the Silent, leader of the Dutch (Calvinist) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in
the Prinsenhof in Delft held services in French. The practice has continued to the present day. The Prinsenhof is one of the 14 active Walloon churches of the
Dutch Reformed Church.
</item 72>

<item 73>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 73>

<item 74>
Lordship of Frisia
When the Batavian Republic was created in 1795, the Lordship of Frisia was abolished as a relic of the Ancien Régime.
</item 74>

<item 75>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 75>

<item 76>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 76>

<item 77>
Cornelis de Houtman
Cornelis de Houtman (2 April 1565 – 1 September 1599), brother of Frederick de Houtman, was a Dutch explorer who discovered a new sea route from Europe to
Indonesia and who thus begun the Dutch spice trade. At the time, the Portuguese Empire held a monopoly on the spice trade, and the voyage was a symbolic victory
for the Dutch, even though the voyage itself was a disaster. Houtman was also a spy, having worked against the Portuguese by bringing back to the Netherlands
privileged nautical information obtained during his stay in Portugal.
</item 77>

<item 78>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 78>

<item 79>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 79>

<item 80>
British Empire
During his voyage, Cook also visited New Zealand, first discovered by Dutch explorer Abel Tasman in 1642, and claimed the North and South islands for the
British crown in 1769 and 1770 respectively. Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods.
European settlement increased through the early decades of the 19th century, with numerous trading stations established, especially in the North. In 1839, the
New Zealand Company announced plans to buy large tracts of land and establish colonies in New Zealand. On 6 February 1840, Captain William Hobson and around 40
Maori chiefs signed the Treaty of Waitangi. This treaty is considered by many to be New Zealand's founding document, but differing interpretations of the Maori
and English versions of the text have meant that it continues to be a source of dispute.
</item 80>

<item 81>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 81>

<item 82>
06/05
06/05, called "May 6th" in English-speaking countries, is a Dutch 2004 film directed by Theo van Gogh, based on the novel "De Zesde Mei" by Tomas Ross.
</item 82>

<item 83>
Andries Bonger
Andries Bonger (20 May 1861 – 20 January 1936), nicknamed "Dries", was Johanna van Gogh-Bonger's favorite brother. Bonger was a friend of his future
brother-in-law Theo van Gogh in Paris. It was through Andries that Johanna and Theo met. He also knew Vincent van Gogh who called him André in letters.
</item 83>

<item 84>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 84>

<item 85>
David Belbin
He was born in Sheffield, Yorkshire and has lived in Nottingham since attending the University of Nottingham where he earned a degree in English Literature and
American Studies. After university, he taught English and Media Studies in Nottingham before becoming a full-time writer in 1994. Since 2002, he has worked
part-time at Nottingham Trent University, where he teaches Creative Writing.
</item 85>

<item 86>
History of Australia
The first known landing in Australia by Europeans was by Dutch navigator Willem Janszoon in 1606. Twenty - nine other Dutch navigators explored the western and
southern coasts in the 17th century, and dubbed the continent New Holland. Macassan trepangers visited Australia's northern coasts after 1720, possibly earlier.
Other European explorers followed until, in 1770, Lieutenant James Cook charted the east coast of Australia for Great Britain and returned with accounts
favouring colonisation at Botany Bay (now in Sydney), New South Wales.
</item 86>

<item 87>
Tjaarke Maas
Tjaarke Maas started to paint since her early childhood, in Tasmania, Australia, where her family had immigrated from the Netherlands. At the age of 17 she came
back to Europe and went to Willem de Kooning Academy in Rotterdam, and later continued her studies in New York, where she was introduced to the art of icon
painting. The Russian sacred art, literature and philosophy greatly influenced Maas' life and work.
</item 87>

<item 88>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 88>

<item 89>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 89>

<item 90>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 90>

<item 91>
Peter Altenberg
Peter Altenberg (9 March 1859 – 8 January 1919) was a writer and poet from Vienna, Austria. He was key to the genesis of early modernism in the city.
</item 91>

<item 92>
Hans Münstermann
Hans Münstermann (born 1947 in Arnhem) is a Dutch novelist, writer of almost a dozen novels. About half of them form a generational novel sequence that follows
the life of a baby boomer named Andreas Klein, the son of a Dutch mother and a German man. His 2006 novel, "De Bekoring", the fifth in that series, won the AKO
Literatuurprijs in 2006; the sixth, "Ik kom je halen als het zomer is", was published in 2010. Münstermann has a doctorate in theatrical studies and has worked
at an academy in Maastricht since the 1980s, and from 1990 to 1995 he was a coordinator in actor training. He has also written a number of novels together with
Jacques Hendrikx, under the pseudonym Jan Tetteroo.
</item 92>

<item 93>
British Empire
At the end of the 16th century, England and the Netherlands began to challenge Portugal's monopoly of trade with Asia, forming private joint-stock companies to
finance the voyages—the English, later British, East India Company and the Dutch East India Company, chartered in 1600 and 1602 respectively. The primary aim of
these companies was to tap into the lucrative spice trade, an effort focused mainly on two regions; the East Indies archipelago, and an important hub in the
trade network, India. There, they competed for trade supremacy with Portugal and with each other. Although England ultimately eclipsed the Netherlands as a
colonial power, in the short term the Netherlands' more advanced financial system and the three Anglo-Dutch Wars of the 17th century left it with a stronger
position in Asia. Hostilities ceased after the Glorious Revolution of 1688 when the Dutch William of Orange ascended the English throne, bringing peace between
the Netherlands and England.
</item 93>

<item 94>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 94>

<item 95>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 95>

<item 96>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 96>

<item 97>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 97>

<item 98>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 98>

<item 99>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 99>

<item 100>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 100>
=== END ITEM id=0c2ff0905e903039 ===

=== ITEM id=f8d76713dab03a9f ===
Gold sentences and facts:
Sentence 0: In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The Carolina Hurricanes NHL hockey team is also located in the city.
  Fact 0.0: In Raleigh many tourists visit the Capital.
  Fact 0.1: In Raleigh many tourists visit the African American Cultural Complex.
  Fact 0.2: In Raleigh many tourists visit the Contemporary Art Museum of Raleigh.
  Fact 0.3: In Raleigh many tourists visit the Gregg Museum of Art & Design at NCSU.
  Fact 0.4: In Raleigh many tourists visit Haywood Hall House & Gardens.
  Fact 0.5: In Raleigh many tourists visit Marbles Kids Museum.
  Fact 0.6: In Raleigh many tourists visit the North Carolina Museum of Art.
  Fact 0.7: In Raleigh many tourists visit the North Carolina Museum of History.
  Fact 0.8: In Raleigh many tourists visit the North Carolina Museum of Natural Sciences.
  Fact 0.9: In Raleigh many tourists visit the North Carolina Sports Hall of Fame.
  Fact 0.10: In Raleigh many tourists visit the Raleigh City Museum.
  Fact 0.11: In Raleigh many tourists visit the J. C. Raulston Arboretum.
  Fact 0.12: In Raleigh many tourists visit the Joel Lane House.
  Fact 0.13: In Raleigh many tourists visit the Mordecai House.
  Fact 0.14: In Raleigh many tourists visit Montfort Hall.
  Fact 0.15: In Raleigh many tourists visit the Pope House Museum.
  Fact 0.16: The Carolina Hurricanes NHL hockey team is located in Raleigh.
Sentence 1: The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few days afterwards, with the Stanley Cup Finals held in early June.
  Fact 1.0: The 2018–19 NHL season will be the 102nd season of operation of the National Hockey League.
  Fact 1.1: The 2018–19 NHL season will be the 101st season of play of the National Hockey League.
  Fact 1.2: 31 teams will compete in the 2018–19 NHL season.
  Fact 1.3: The 2018–19 NHL regular season will be an 82-game regular season.
  Fact 1.4: The 2018–19 NHL regular season is scheduled to begin on October 3, 2018.
  Fact 1.5: The 2018–19 NHL regular season is scheduled to end on April 6, 2019.
  Fact 1.6: The 2019 Stanley Cup playoffs will begin a few days after the 2018–19 regular season ends.
  Fact 1.7: The 2019 Stanley Cup Finals are held in early June.

Retrieved items:
<item 1>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 1>

<item 2>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 2>

<item 3>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 3>

<item 4>
Brett Pesce
Brett Pesce (born November 15, 1994) is an American professional ice hockey defenseman currently playing for the Carolina Hurricanes of the National Hockey
League (NHL). He was drafted 66th overall by the Hurricanes in the 2013 NHL Entry Draft.
</item 4>

<item 5>
Nolan Pratt
Nolan Pratt was selected in the 5th round, 115th overall, in the 1993 NHL Entry Draft by the Hartford Whalers from the Portland Winter Hawks of the Western
Hockey League. Pratt made his NHL debut in the 1996–97 season with the Hartford Whalers, in the last year of the franchise. Pratt would then move with the team
to the Carolina Hurricanes.
</item 5>

<item 6>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 6>

<item 7>
Brock McGinn
Brock McGinn (born February 2, 1994) is a Canadian professional ice hockey forward currently playing for the Carolina Hurricanes of the National Hockey League
(NHL). He was drafted 47th overall by the Hurricanes in the 2012 NHL Entry Draft.
</item 7>

<item 8>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 8>

<item 9>
2016 Atlantic hurricane season
The 2016 Atlantic hurricane season was the first above - average and costliest hurricane season since 2012. The season officially started on June 1 and ended on
November 30, though the first storm, Hurricane Alex which formed in the Northeastern Atlantic, developed on January 12, being the first hurricane to develop in
January since 1938. The final storm, Otto, crossed into the Eastern Pacific on November 25, a few days before the official end. Following Alex, Tropical Storm
Bonnie brought flooding to South Carolina and portions of North Carolina. Tropical Storm Colin in early June brought minor flooding and wind damage to parts of
the Southeastern United States, especially Florida. Hurricane Earl left 94 fatalities in the Dominican Republic and Mexico, 81 of which occurred in the latter.
In early September, Hurricane Hermine, the first hurricane to make landfall in Florida since Hurricane Wilma in 2005, brought extensive coastal flooding damage
especially to the Forgotten and Nature coasts of Florida. Hermine was responsible for five fatalities and about $550 million (2016 USD) in damage.
</item 9>

<item 10>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 10>
=== END ITEM id=f8d76713dab03a9f ===
