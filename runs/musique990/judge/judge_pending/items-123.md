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

=== ITEM id=4a88f0aa7abe8424 ===
Gold sentences and facts:
Sentence 0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo), Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
  Fact 0.0: Antonio Vivaldi composed a mandolin concerto, Concerto in C major Op.3 6.
  Fact 0.1: Antonio Vivaldi composed two concertos for two mandolins and orchestra.
  Fact 0.2: Wolfgang Amadeus Mozart placed the mandolin in his 1787 work Don Giovanni.
  Fact 0.3: Beethoven created four variations of the mandolin.
  Fact 0.4: Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707.
  Fact 0.5: George Frideric Handel composed Alexander Balus in 1748.
  Fact 0.6: Giovani Battista Gervasio composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.7: Giuseppe Giuliano composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.8: Emanuele Barbella composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.9: Domenico Scarlatti composed Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo.
  Fact 0.10: Addiego Guerra composed a Sonata in G major for Mandolin and Basso Continuo.
Sentence 1: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 1.0: Orlando furioso RV 819 was staged at Teatro San Angelo, Venice, in 1714.
  Fact 1.1: Orlando furioso RV 819 is a three-act opera.
  Fact 1.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 1.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 1.4: Orlando furioso RV 819 is a recomposition of an Orlando furioso written by Giovanni Alberto Ristori.
  Fact 1.5: Giovanni Alberto Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's impresa in 1713.
  Fact 1.6: Music from Giovanni Alberto Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 1.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera an RV number.
  Fact 1.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 1.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 2: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 2.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 2.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 2.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 2.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 2.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 2.5: Plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 2.6: Over 10% of Amsterdam's population died in 1623–25.
  Fact 2.7: Over 10% of Amsterdam's population died again in 1635–36.
  Fact 2.8: Over 10% of Amsterdam's population died again in 1655.
  Fact 2.9: Over 10% of Amsterdam's population died again in 1664.
  Fact 2.10: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 2.11: The plague of 1576–77 killed 50,000 in Venice.
  Fact 2.12: The plague of 1576–77 in Venice killed almost a third of the population.
  Fact 2.13: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 2.14: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 2.15: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 2.16: Over 60% of Norway's population died in 1348–50.
  Fact 2.17: The last plague outbreak ravaged Oslo in 1654.

Retrieved items:
<item 1>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 1>

<item 2>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 2>

<item 3>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 3>

<item 4>
Overture in the French style, BWV 831
The Overture in the French style, BWV 831, original title Ouvertüre nach Französischer Art, also known as the French Overture and published as the second half
of Clavier-Übung II in 1735 (paired with the "Italian Concerto"), is a suite in B minor for two-manual harpsichord written by Johann Sebastian Bach. An earlier
version of this work exists, in the key of C minor (BWV 831a); the work was transposed into B minor to complete the cycle of tonalities in Parts One and Two of
the Clavier-Übung. The keys of the six Partitas (B major, C minor, A minor, D major, G major, E minor) form a sequence of intervals going up and then down by
increasing amounts: a second up (B to C), a third down (C to A), a fourth up (A to D), a fifth down (D to G), and finally a sixth up (G to E).
</item 4>

<item 5>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 5>

<item 6>
Orlando furioso (Vivaldi, 1714)
Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly
related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been
very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore,
Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
</item 6>

<item 7>
Scanderbeg (opera)
Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first
performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been
preserved, only fragments of the original score remain.
</item 7>

<item 8>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 8>

<item 9>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 9>

<item 10>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 10>
=== END ITEM id=4a88f0aa7abe8424 ===

=== ITEM id=9981e3bdabb75b91 ===
Gold sentences and facts:
Sentence 0: The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
  Fact 0.0: The Martin Marietta Corporation was an American company founded in 1961.
  Fact 0.1: The Martin Marietta Corporation was founded through the merger of Glenn L. Martin Company and American Marietta Corporation.
  Fact 0.2: The combined Martin Marietta company became a leader in chemicals, aerospace, and electronics.
  Fact 0.3: In 1995, Martin Marietta merged with Lockheed Corporation to form Lockheed Martin.
Sentence 1: The Martin BM was a 1930s American torpedo bomber built by the Glenn L. Martin Company for the United States Navy.
  Fact 1.0: The Martin BM was a 1930s American torpedo bomber.
  Fact 1.1: The Martin BM was built by the Glenn L. Martin Company.
  Fact 1.2: The Martin BM was built for the United States Navy.

Retrieved items:
<item 1>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 1>

<item 2>
Guild Guitar Company
The Guild Guitar Company is a United States-based guitar manufacturer founded in 1952 by Alfred Dronge, a guitarist and music-store owner, and George Mann, a
former executive with the Epiphone Guitar Company. The brand name currently exists as a brand under Córdoba Music Group.
</item 2>

<item 3>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 3>

<item 4>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 4>

<item 5>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 5>

<item 6>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 6>

<item 7>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 7>

<item 8>
General Electric
GE's history of working with turbines in the power-generation field gave them the engineering know-how to move into the new field of aircraft
turbosuperchargers.[citation needed] Led by Sanford Alexander Moss, GE introduced the first superchargers during World War I, and continued to develop them
during the Interwar period. Superchargers became indispensable in the years immediately prior to World War II, and GE was the world leader in exhaust-driven
supercharging when the war started. This experience, in turn, made GE a natural selection to develop the Whittle W.1 jet engine that was demonstrated in the
United States in 1941. GE ranked ninth among United States corporations in the value of wartime production contracts. Although their early work with Whittle's
designs was later handed to Allison Engine Company, GE Aviation emerged as one of the world's largest engine manufacturers, second only to the British company,
Rolls-Royce plc.
</item 8>

<item 9>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 9>

<item 10>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 10>

<item 11>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 11>

<item 12>
Boeing South Carolina
Boeing South Carolina (previously Boeing Charleston) is an assembly site for Boeing's Commercial Airplanes division, located in North Charleston, South
Carolina. The site is the major manufacturing, assembly and delivery site for Boeing commercial aircraft in the eastern United States and is one of the largest
employment centers in the state. The site currently serves as one of two final assembly and delivery points for the Boeing 787 Dreamliner. The site has seen
rapid investment and growth since Boeing made a number of purchases in 2008 and 2009 from its former suppliers Vought and Global Aeronautica who had factories
there. The Boeing South Carolina Delivery Center, a 57,920 - square - foot (5,381 m) facility, opened on Nov. 12, 2011, and delivers South Carolina - built 787s
to customers from around the world. As of September 28, 2017 the site employs 6,943 workers and contractors
</item 12>

<item 13>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 13>

<item 14>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 14>

<item 15>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 15>

<item 16>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 16>

<item 17>
Bristol Commercial Vehicles
Bristol Commercial Vehicles was a vehicle manufacturer located in Bristol, England. Most production was of buses but trucks and railbus chassis were also built.
</item 17>

<item 18>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 18>

<item 19>
Intrall
Intrall, or International Truck Alliance, is a Russo-British automotive company with headquarters in London, England, and manufacturing in Poland. At the end of
2003, the company acquired from Intrall Treasury factory of Daewoo Motor Poland in Lublin, then operating from January 2004 to 2007 years, called Intrall
Poland. Under the new production in 2005, FSC Lublin and Honker models were produced under the "Intrall" brand. In 2006 the company acquired the rights to
produce models of trucks of the Czech brand Praga. A brand-new commercial van/truck was developed called the "Intrall Lubo".
</item 19>

<item 20>
Mandolin
At the very end of the 19th century, a new style, with a carved top and back construction inspired by violin family instruments began to supplant the
European-style bowl-back instruments in the United States. This new style is credited to mandolins designed and built by Orville Gibson, a Kalamazoo, Michigan
luthier who founded the "Gibson Mandolin-Guitar Manufacturing Co., Limited" in 1902. Gibson mandolins evolved into two basic styles: the Florentine or F-style,
which has a decorative scroll near the neck, two points on the lower body and usually a scroll carved into the headstock; and the A-style, which is pear shaped,
has no points and usually has a simpler headstock.
</item 20>

<item 21>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 21>

<item 22>
James G. Sterchi
James Gilbert Sterchi (June 23, 1867 – December 9, 1932) was an American businessman, best known as the cofounder and head of the furniture wholesaler, Sterchi
Brothers Furniture Company. At its height, Sterchi Brothers was the world's largest furniture store chain, with sixty-five stores across the southeastern United
States and a worldwide customer base. In 1946, the company became the first Knoxville-based firm to be listed on the New York Stock Exchange. The company's
ten-story headquarters, now called Sterchi Lofts, stands prominently along Knoxville's skyline, and Sterchi's home in northern Knoxville, Stratford Mansion, is
listed on the National Register of Historic Places.
</item 22>

<item 23>
Ryan Aeronautical
The Ryan Aeronautical Company was founded by T. Claude Ryan in San Diego, California in 1934. It became part of Teledyne in 1969, and of Northrop Grumman when
the latter company purchased Teledyne in 1999. Ryan built several historically and technically significant aircraft, including four innovative V/STOL designs,
but its most successful production aircraft was the Ryan Firebee line of unmanned drones used as target drones and unmanned air vehicles.
</item 23>

<item 24>
Ferrari 575M Maranello
The Ferrari 575M Maranello (Type F133) is a two-seat, two-door, grand tourer manufactured by Italian automobile manufacturer Ferrari. Launched in 2002, it is
essentially an updated 550 Maranello featuring minor styling changes from Pininfarina. The 575M was replaced by the 599 GTB in the first half of 2006.
</item 24>

<item 25>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 25>

<item 26>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 26>

<item 27>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 27>

<item 28>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 28>

<item 29>
Hale & Kilburn
The Hale & Kilburn company of Philadelphia was a furniture manufacturing company founded by Henry S. Hale and Cheney Kilburn. The Hale & Kilburn company's
primary business was the production of railroad car seats for the greatly expanding American railroad companies. The Hale & Kilburn company was sold to J.P.
Morgan & Co. in 1911 for $9 million.
</item 29>

<item 30>
White Motor Company
The White Motor Company was an American automobile, truck, bus and agricultural tractor manufacturer from 1900 until 1980. The company also produced bicycles,
roller skates, automatic lathes, and sewing machines. Before World War II, the company was based in Cleveland, Ohio. White Diesel Engine Division in
Springfield, Ohio, manufactured diesel engine generators, which powered U.S. military equipment and infrastructure, namely Army Nike and Air Force Bomarc launch
complexes, and other guided missile installations and proving grounds, sections of SAGE and DEW Line stations, radars, combat direction centers and other ground
facilities of the U.S. aerospace defense ring, such as the Texas Towers.
</item 30>

<item 31>
Aero A.12
The Aero A.12 was a Czechoslovakian biplane light bomber and military reconnaissance aircraft manufactured in small numbers shortly after World War I. Although
reminiscent of the Hansa-Brandenburg-designed aircraft that Aero was building during the war under licence as the Ae.10, the A.12 was the company's own design.
It is perhaps most significant as the direct descendant of the highly successful A.11 and its various derivatives. An example of the type is preserved at the
Letecké Muzeum in Kbely.
</item 31>

<item 32>
Piasecki Helicopter
The Piasecki Helicopter Corporation was founded in 1940 by Frank Piasecki as the "P-V Engineering Forum". It first became known as "Piasecki Helicopter" in
1946. The PV-2 was the second helicopter flown in the United States (following Igor Sikorsky's VS-300), and was designed and flown by Frank Piasecki in 1943.
</item 32>

<item 33>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 33>

<item 34>
3M
The 3M Company, formerly known as the Minnesota Mining and Manufacturing Company is an American multinational conglomerate corporation operating in the fields
of industry, worker safety, health care, and consumer goods. The company produces a variety of products, including adhesives, abrasives, laminates, passive fire
protection, personal protective equipment, window films, paint protection films, dental and orthodontic products, electrical & electronic connecting and
insulating materials, medical products, car-care products, electronic circuits, healthcare software and optical films. It is based in Maplewood, Minnesota, a
suburb of St. Paul.
</item 34>

<item 35>
Mercedes-Benz T2
The Mercedes-Benz T2 was a transporter manufactured by Daimler-Benz. The T2 is also known as the "Düsseldorf transporter", since it was built in Düsseldorf from
1967 on. The third series, built from 1996 at Ludwigsfelde, was branded the Mercedes-Benz Vario. Some T2s were assembled by Mercedes-Benz España in their
Alcobendas assembly plant.
</item 35>

<item 36>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 36>

<item 37>
AGM-86 ALCM
The AGM-86 ALCM is an American subsonic air-launched cruise missile (ALCM) built by Boeing and operated by the United States Air Force. This missile was
developed to increase the effectiveness and survivability of the Boeing B-52H Stratofortress bomber. In combination, the missile dilutes an enemy's forces and
complicates air defense of its territory.
</item 37>

<item 38>
GAM-63 RASCAL
The GAM-63 RASCAL was a supersonic air-to-surface missile that was developed by the Bell Aircraft Company. The RASCAL was the United States Air Force's first
nuclear armed standoff missile. The RASCAL was initially designated the ASM-A-2, then re-designated the B-63 in 1951 and finally re-designated the GAM-63 in
1955. The name RASCAL was the acronym for RAdar SCAnning Link, the missile's guidance system. The RASCAL project was cancelled in September 1958.
</item 38>

<item 39>
Martin Lee Ka-shing
Martin Lee Ka-shing (born 1971) is the co-chairman of Henderson Land Development, one of the largest property developers in Hong Kong, and the Hong Kong and
China Gas Company Limited.
</item 39>

<item 40>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 40>

<item 41>
Arnold Schwarzenegger
In 1968, Schwarzenegger and fellow bodybuilder Franco Columbu started a bricklaying business. The business flourished thanks to the pair's marketing savvy and
an increased demand following the 1971 San Fernando earthquake. Schwarzenegger and Columbu used profits from their bricklaying venture to start a mail order
business, selling bodybuilding and fitness-related equipment and instructional tapes.
</item 41>

<item 42>
Union Mill Complex
The Union Mill Complex, (also Bischoff's Chocolate Factory), is located at the junction of Milton Avenue (NY 50) and Prospect Street in Ballston Spa, New York,
United States. It is a complex of three late 19th-century brick buildings on a 4-acre (1.6 ha) lot, and the ruins of a dam.
</item 42>

<item 43>
Cargo 360
On July 30, 2007 Oak Hill Capital Partners acquired Southern Air and merged the two airlines into one, giving birth to Southern Air Holdings, Inc. Consequently,
Cargo 360 was absorbed into Southern Air in January 2008 and ceased operating under its own colors.
</item 43>

<item 44>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 44>

<item 45>
Market Square (High Point, North Carolina)
Market Square is a furniture showroom complex in High Point, North Carolina, owned by International Market Centers which is the largest building in North
Carolina on the National Register of Historic Places (NRHP), and the sixth largest in the United States. Known also as Tomlinson Chair Manufacturing Company
Complex, it was listed on the NRHP under that name. The former manufacturing complex includes the oldest factory building in the city, and its renovation has
been credited with making High Point a successful furniture exhibition center. A 16-story addition in 1990 is one of the city's tallest buildings.
</item 45>

<item 46>
Superior Drill Company
Superior Drilling Company was a manufacturer of farming implements that formed in the late 1800' to 1903 in Springfield, Ohio, United States.
</item 46>

<item 47>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 47>

<item 48>
EMD E6
The EMD E6 was a , A1A-A1A, passenger train locomotive manufactured by Electro-Motive Corporation, and its corporate successor, General Motors Electro-Motive
Division, of La Grange, Illinois. The cab version, E6A, was manufactured from November 1939 to September 1942; 91 were produced. The booster version, E6B, was
manufactured from April 1940 to February 1942; 26 were produced. The was achieved by putting two , 12-cylinder, model 567 engines in the engine compartment.
Each engine drove its own electrical generator to power the traction motors. The E6 was the seventh model in a long line of passenger diesels of similar design
known as EMD E-units.
</item 48>

<item 49>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 49>

<item 50>
Modelo Brewery
Modelo Brewery designed by the Cuban architect, Enrique Luis Varela, was built in 1948 for Compañia Ron Bacardi S.A.. Its address is Corner of Carretera Central
(at the corner of 52), Cotorro, Havana, Cuba. This industrial building marries the monumental proportions that are typical of Varela's works (such as Revolution
Square in Havana), with the energy of flow of a modern approach. The corner is smartly resolved as a cylinder that becomes a hinge between the two facades. One
side is dotted with small, reiterated windows and the other almost blank, marked by horizontal bands reminiscent of streamlined architecture.
</item 50>

<item 51>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 51>

<item 52>
Michael Waltrip Racing
Michael Waltrip Racing Holdings LLC, doing business as Michael Waltrip Racing ("MWR"), was an American professional stock car racing team that last competed
full-time in the NASCAR Sprint Cup Series. The company was as a 50–50 partnership between Robert Kauffman, the founder and managing partner of Fortress
Investment Group, and two-time Daytona 500 winner Michael Waltrip, who first established the team in 1996 in the Busch Series (now Xfinity Series). The team was
the first full-time three-car team to field Toyota Camrys when Toyota entered the Sprint Cup racing fold in 2007, before being joined by Joe Gibbs Racing in
2008. MWR was also the last original Toyota team in the Sprint Cup Series to still be in operation, as Bill Davis Racing and Red Bull Racing Team have both
ceased operations.
</item 52>

<item 53>
Zoomlion
Founded in 1992 as Changsha Hi-tech Development Area Zoomlion Construction Mechanical Industry Company, one of its first products were concrete pumps. The
company grew out of a subsidiary founded in 1956 in Beijing, as part of the first Ministry of Machinery Industry, Ministry of Construction, Central Enterprise
Work Committee.
</item 53>

<item 54>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 54>

<item 55>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 55>

<item 56>
Litton Industries
Litton Industries was a large defense contractor in the United States named after inventor Charles Litton, Sr., bought by the Northrop Grumman Corporation in
2001.
</item 56>

<item 57>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 57>

<item 58>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 58>

<item 59>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 59>

<item 60>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 60>

<item 61>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 61>

<item 62>
Aerojet
Aerojet was an American rocket and missile propulsion manufacturer based primarily in Rancho Cordova, California, with divisions in Redmond, Washington, Orange
and Gainesville in Virginia, and Camden, Arkansas. Aerojet was owned by GenCorp. In 2013, Aerojet was merged by GenCorp with the former Pratt & Whitney
Rocketdyne to form Aerojet Rocketdyne.
</item 62>

<item 63>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 63>

<item 64>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 64>

<item 65>
Stoddard-Hamilton Glasair III
The Stoddard-Hamilton Glasair III is an American two-seat dual-control monoplane designed and built by Stoddard-Hamilton Aircraft of Arlington, Washington as an
addition to the Glasair range of aircraft for amateur construction. Glasair I, II and III assets were purchased by Advanced Aero Components in September, 2017.
</item 65>

<item 66>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 66>

<item 67>
Bristol 403
The Bristol 403 is a luxury car which was produced from 1953 to 1955 by British manufacturer Bristol Aeroplane Co. (whose car division later became Bristol
Cars). The 403 was the third of the eventual five series of Bristols powered by the BMW-derived pushrod straight-six engine. It replaced the Bristol 401 and 402
in 1953 and continued in production for two years.
</item 67>

<item 68>
Martin BM
The Martin BM was a 1930s American torpedo bomber built by the Glenn L. Martin Company for the United States Navy.
</item 68>

<item 69>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 69>

<item 70>
Alexandre Martin
Alexandre Martin (27 April 1815 – 28 May 1895), nicknamed Albert l'Ouvrier ("Albert the Worker"), was a French socialist statesman of the French Second
Republic. He was the first member of the industrial working class to be in French government.
</item 70>

<item 71>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 71>

<item 72>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 72>

<item 73>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 73>

<item 74>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 74>

<item 75>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 75>

<item 76>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 76>

<item 77>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 77>

<item 78>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 78>

<item 79>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 79>

<item 80>
.50 BMG
During World War II the .50 BMG was primarily used in the M2 Browning machine gun, in both its "light barrel" aircraft mount version and the "heavy barrel" (HB)
version on ground vehicles, for anti-aircraft purposes. An upgraded variant of the M2 Browning HB machine gun used during World War II is still in use today.
Since the mid-1950s, some armored personnel carriers and utility vehicles have been made to withstand 12.7 mm machine gun fire, restricting the destructive
capability of the M2. It still has more penetrating power than lighter weapons such as general-purpose machine guns, though it is significantly heavier and more
cumbersome to transport. Its range and accuracy, however, are superior to light machine guns when fixed on tripods, and it has not been replaced as the standard
caliber for Western vehicle-mounted machine guns (Soviet and CIS armored vehicles mount 12.7×108mm NSVs, which are ballistically similar to .50 BMGs).
</item 80>

<item 81>
Packard Automotive Plant
The Packard plant was opened in 1903 and at the time was considered the most modern automobile manufacturing facility in the world, with skilled craftsmen
involved in over eighty trades. The factory complex closed in 1958, though other businesses operated on the premises or used it for storage until the late
1990s.
</item 81>

<item 82>
Martha Smith
Martha Anne Smith (born October 16, 1952) is an American actress, model and real estate broker. Smith attended Michigan State University, where she acquired
fluency in French and Italian.
</item 82>

<item 83>
Ensign Manufacturing Company
Ensign Manufacturing Company, founded as Ensign Car Works in 1872, was a railroad car manufacturing company based in Huntington, West Virginia. In the 1880s and
1890s Ensign's production of wood freight cars made the company one of the three largest sawmill operators in Cabell County. In 1899, Ensign and twelve other
companies were merged to form American Car and Foundry Company.
</item 83>

<item 84>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 84>

<item 85>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 85>

<item 86>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 86>

<item 87>
Commer
Commer was a British manufacturer of commercial vehicles from 1905 until 1979. Commer vehicles included car-derived vans, light vans, medium to heavy commercial
trucks, military vehicles and buses. The company also designed and built some of its own diesel engines for its heavy commercial vehicles.
</item 87>

<item 88>
Adtranz
The company was created in 1996 in the merger of Daimler-Benz's and ABB's rail equipment manufacturing facilities. In 1999 DaimlerChrysler (now Daimler AG)
bought ABB's shares and changed its official name to "DaimlerChrysler Rail Systems". Bombardier Transportation acquired the company in 2001, at which time
Adtranz was the world's second largest manufacturer of such equipment. The acquisition significantly increased the size of Bombardier's rail industry holdings
making Bombardier the largest rail equipment manufacturer in the world.
</item 88>

<item 89>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 89>

<item 90>
Holsman Automobile Company
The Holsman Automobile Company was an early United States automobile manufacturer in Chicago, Illinois, between 1901 and 1910. Founded by Henry K. Holsman, the
company produced a high wheeler automobile.
</item 90>

<item 91>
GeminiJets
GeminiJets is a diecast model airplane manufacturer based in Las Vegas, Nevada, United States founded in 1998 under the name of SkyJets. The product line is
named GeminiJets, but ADI (Airliners Distributing Inc.) is the founding company holding the production licenses from airlines and aircraft manufacturers,
including but not limited to Boeing, Airbus, McDonnell Douglas, and Embraer. ADI makes and markets aircraft in several different scales.
</item 91>

<item 92>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 92>

<item 93>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 93>

<item 94>
Benjamin Franklin Bailey
A native of Sheridan, Michigan, Benjamin Franklin Bailey studied electrical engineering at the University of Michigan and later held the positions of chief
engineer of the Fairbanks Morse Electrical Manufacturing Company and Howell Electrical Motor Company, director of Bailey Electrical Company, and vice-president
and director of the Fremont Motor Corporation.
</item 94>

<item 95>
Short Scion
The Short S.16 Scion and Scion II were 1930s British two-engine, cantilever monoplanes built by Short Brothers and (under licence) by Pobjoy Airmotors and
Aircraft Ltd. in Rochester, Kent between 1933 and 1937. Altogether 22 Scion/Scion II aircraft were built and they provided useful service to operators working
from small airstrips/water courses in many parts of the globe, including Europe, the Near and Middle East, Sierra Leone, Papua New Guinea and Australia. Many
were impressed into the RAF during the Second World War, providing pilot ferry services, anti-aircraft co-operation and radar calibration duties. Of the
civilian Scions, at least two were still operating in Australia in 1966, one having been re-engined with de Havilland Gipsy Minor engines.
</item 95>

<item 96>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 96>

<item 97>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 97>

<item 98>
AMC Gremlin
The AMC Gremlin (also American Motors Gremlin) is an American subcompact automobile introduced in 1970, manufactured and marketed in a single, two-door body
style in America (1970-1978) by American Motors Corporation (AMC) — as well as in Mexico (1974-1978) by AMC's Vehículos Automotores Mexicanos (VAM) subsidiary.
</item 98>

<item 99>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 99>

<item 100>
Pontiac Firebird
Pontiac Firebird Trans Am Overview Manufacturer General Motors Production 1969 -- 2002 Body and chassis Class Pony car, Muscle car Body style 2 - door
convertible 1969, 1987 -- 1989 Pontiac sanctioned special edition, 1991 -- 1992, 1994 -- 2002 2 - door coupe 1969 -- 2002 Layout FR layout Platform F - body
</item 100>
=== END ITEM id=9981e3bdabb75b91 ===
