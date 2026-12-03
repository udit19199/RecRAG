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

=== ITEM id=d48469823e48e050 ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 0.1: Earlier reform attempts before Luther were made by Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.2: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.3: Luther began by criticising the sale of indulgences.
  Fact 0.4: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.5: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.6: The Protestant Reformation incorporated doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.7: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.8: The core motivation behind these changes was theological.
  Fact 0.9: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 0.10: Other factors included the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.11: Other factors included the perceived corruption of the Roman Curia.
  Fact 0.12: Other factors included the impact of humanism.
  Fact 0.13: Other factors included the new learning of the Renaissance, which questioned much traditional thought.
Sentence 1: Laurean Rugambwa (July 12, 1912 – December 8, 1997) was the first modern native African Cardinal of the Roman Catholic Church. He served as Archbishop of Dar es Salaam from 1968 to 1992, and was elevated to the cardinalate in 1960.
  Fact 1.0: Laurean Rugambwa was born July 12, 1912.
  Fact 1.1: Laurean Rugambwa died December 8, 1997.
  Fact 1.2: Laurean Rugambwa was the first modern native African Cardinal of the Roman Catholic Church.
  Fact 1.3: Laurean Rugambwa served as Archbishop of Dar es Salaam from 1968 to 1992.
  Fact 1.4: Laurean Rugambwa was elevated to the cardinalate in 1960.
Sentence 2: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 2.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 2.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg, to the west.
  Fact 2.2: The district-free city of Dessau-Roßlau is a neighbor of Wittenberg.
  Fact 2.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg are neighbors of Wittenberg.
  Fact 2.4: The district of Nordsachsen in the Free State of Saxony is a neighbor of Wittenberg.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther made harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Luther was, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, a firm adherent of that view.
  Fact 3.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 3.6: At that time, the Immaculate Conception was undefined in the Church.
  Fact 3.7: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.8: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 3.9: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.10: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 3.11: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.12: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 3.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 3.14: Luther revered Mary.
  Fact 3.15: Luther criticized the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 3.16: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.17: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.18: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.

Retrieved items:
<item 1>
Laurean Rugambwa
Laurean Rugambwa (July 12, 1912 – December 8, 1997) was the first modern native African Cardinal of the Roman Catholic Church. He served as Archbishop of Dar es
Salaam from 1968 to 1992, and was elevated to the cardinalate in 1960.
</item 1>

<item 2>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 2>

<item 3>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 3>

<item 4>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 4>

<item 5>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 5>

<item 6>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 6>

<item 7>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 7>

<item 8>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 8>

<item 9>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 9>

<item 10>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 10>
=== END ITEM id=d48469823e48e050 ===

=== ITEM id=ee22323e2ff11899 ===
Gold sentences and facts:
Sentence 0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
  Fact 0.0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College.
  Fact 0.1: While attending college, Zena Tsarfin entered the publishing industry at 19 as an intern for the magazine 'High Times'.
  Fact 0.2: Zena Tsarfin later returned to 'High Times'.
  Fact 0.3: Zena Tsarfin served as the managing editor of 'High Times' until 2001.
  Fact 0.4: Zena Tsarfin served as the managing editor of 'High Times' again from March 2006 to January 2007.
  Fact 0.5: From 2014 to 2016, Zena Tsarfin was director of digital media at 'High Times'.
Sentence 1: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 1.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 1.1: Brooklyn College is part of the City University of New York.

Retrieved items:
<item 1>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 1>

<item 2>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 2>

<item 3>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 3>

<item 4>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 4>

<item 5>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 5>

<item 6>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 6>

<item 7>
Safari School
Safari School is a BBC Two reality television series presented by Dr Charlotte Uhlenbroek in which eight celebrities take part in a four-week ranger training
course in the Shamwari Game Reserve in South Africa.
</item 7>

<item 8>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 8>

<item 9>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 9>

<item 10>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 10>
=== END ITEM id=ee22323e2ff11899 ===

=== ITEM id=c3c56cfbd0a3d7da ===
Gold sentences and facts:
Sentence 0: While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900); University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
  Fact 0.0: Tinker Air Force Base is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 27,000.
  Fact 0.1: The University of Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 11,900.
  Fact 0.2: The University of Central Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,900.
  Fact 0.3: Norman Regional Hospital is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,800.
Sentence 1: The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.
  Fact 1.0: The Julian P. Kanter Political Commercial Archive is at the University of Oklahoma.
  Fact 1.1: The Julian P. Kanter Political Commercial Archive is a depository for political television and radio commercials.
  Fact 1.2: The purpose of the Julian P. Kanter Political Commercial Archive is to preserve these materials while making them available for research.
  Fact 1.3: The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.

Retrieved items:
<item 1>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 1>

<item 2>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 2>

<item 3>
Harvard University
The Harvard University Library System is centered in Widener Library in Harvard Yard and comprises nearly 80 individual libraries holding over 18 million
volumes. According to the American Library Association, this makes it the largest academic library in the United States, and one of the largest in the world.
Cabot Science Library, Lamont Library, and Widener Library are three of the most popular libraries for undergraduates to use, with easy access and central
locations. There are rare books, manuscripts and other special collections throughout Harvard's libraries; Houghton Library, the Arthur and Elizabeth
Schlesinger Library on the History of Women in America, and the Harvard University Archives consist principally of rare and unique materials. America's oldest
collection of maps, gazetteers, and atlases both old and new is stored in Pusey Library and open to the public. The largest collection of East-Asian language
material outside of East Asia is held in the Harvard-Yenching Library.
</item 3>

<item 4>
Julian P. Kanter Political Commercial Archive
The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of
the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an
official project by Save America's Treasures.
</item 4>

<item 5>
Kent Free Library
During the 2004–06 expansion, the three previous additions to the original Carnegie library were demolished and a new three-story addition was built in their
places while the original Carnegie library was renovated and restored. The addition tripled available space to approximately . During construction, the library
was housed in Kent's University Plaza shopping center. The current building and the renovated Carnegie portion opened on September 26, 2006, 103 years after the
Carnegie library first opened.
</item 5>

<item 6>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 6>

<item 7>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 7>

<item 8>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 8>

<item 9>
Jerald Posman
Jerald Posman is Vice President for Administration and Finance at the City College of New York, a senior college of the City University of New York. Prior to
that, he served most recently as Senior Vice President and COO for six and a half years at York College, City University of New York. He received his
undergraduate degree in English Literature from the City College of New York and MBA from the Harvard Business School, Harvard University.
</item 9>

<item 10>
Walter P. Reuther Library
The Walter P. Reuther Library, Archives of Labor and Urban Affairs, located on the campus of Wayne State University in Detroit, Michigan, contains millions of
primary source documents related to the labor history of the United States, urban affairs, and the Wayne State University Archives. The building is named for
UAW President and Congress of Industrial Organizations President Walter Reuther.
</item 10>
=== END ITEM id=c3c56cfbd0a3d7da ===

=== ITEM id=2b8422412afe4999 ===
Gold sentences and facts:
Sentence 0: Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow performing a song and dance show.
  Fact 0.0: Mickey's Revue is a 1932 Walt Disney cartoon.
  Fact 0.1: Mickey's Revue was directed by Wilfred Jackson.
  Fact 0.2: Mickey's Revue features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow.
  Fact 0.3: In Mickey's Revue, those characters perform a song and dance show.
Sentence 1: Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
  Fact 1.0: Mickey generally appears alongside his girlfriend Minnie Mouse.
  Fact 1.1: Mickey generally appears alongside his pet dog Pluto.
  Fact 1.2: Mickey generally appears alongside his friend Donald Duck.
  Fact 1.3: Mickey generally appears alongside his friend Goofy.
  Fact 1.4: Mickey generally appears alongside his nemesis Pete.
  Fact 1.5: Mickey generally appears alongside other characters besides these, see Mickey Mouse universe.
  Fact 1.6: Originally, Mickey was characterized as a cheeky lovable rogue.
  Fact 1.7: Over time, Mickey was rebranded as a nice guy.
  Fact 1.8: Mickey was usually seen as an honest and bodacious hero.
  Fact 1.9: In 2009, Disney began to rebrand the character again.
  Fact 1.10: The 2009 rebranding put less emphasis on Mickey's friendly, well-meaning persona.
  Fact 1.11: The 2009 rebranding reintroduced the more menacing and stubborn sides of Mickey's personality.
  Fact 1.12: The 2009 rebranding began with the video game 'Epic Mickey'.

Retrieved items:
<item 1>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 1>

<item 2>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 2>

<item 3>
Mickey Mouse
Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see
Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and
bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more
menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
</item 3>

<item 4>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 4>

<item 5>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 5>

<item 6>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 6>

<item 7>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 7>

<item 8>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 8>

<item 9>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 9>

<item 10>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 10>
=== END ITEM id=2b8422412afe4999 ===

=== ITEM id=5a0ed3df2c110a74 ===
Gold sentences and facts:
Sentence 0: John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War. Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form of government on the church.
  Fact 0.0: John Knox (1505–1572) was a Scot.
  Fact 0.1: John Knox had spent time studying under Calvin in Geneva.
  Fact 0.2: John Knox returned to Scotland.
  Fact 0.3: John Knox urged his countrymen to reform the Church in line with Calvinist doctrines.
  Fact 0.4: A period of religious convulsion and political conflict culminated in a victory for the Protestant party at the Siege of Leith.
  Fact 0.5: The authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560.
  Fact 0.6: The Church was eventually organised by Andrew Melville along Presbyterian lines.
  Fact 0.7: The Church became the national Church of Scotland.
  Fact 0.8: King James VI and I moved the Church of Scotland towards an episcopal form of government.
  Fact 0.9: In 1637, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church of Scotland to use the Book of Common Prayer.
  Fact 0.10: Charles I was the successor of James VI and I.
  Fact 0.11: The attempt resulted in an armed insurrection, with many Scots signing the Solemn League and Covenant.
  Fact 0.12: The Covenanters served as the government of Scotland for nearly a decade.
  Fact 0.13: The Covenanters sent military support to the Parliamentarians during the English Civil War.
  Fact 0.14: Following the restoration of the monarchy in 1660, Charles II reinstated an episcopal form of government on the church.
  Fact 0.15: Charles II initially received support from the Covenanters.
Sentence 1: Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17 years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
  Fact 1.0: Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman.
  Fact 1.1: Margaret Knox was the second wife of Scottish reformer John Knox.
  Fact 1.2: Margaret Knox married John Knox when she was 17 years old and he was 54.
  Fact 1.3: The marriage caused consternation from Mary, Queen of Scots.
  Fact 1.4: The couple had married without having obtained royal consent.

Retrieved items:
<item 1>
Margaret Boozer
Margaret A Boozer (born 1966) is an American ceramist and sculpture artist, best known for her clay and ceramic compositions, or landscapes, that focus on the
individuality, history, and geology of the clay used as subject matters.
</item 1>

<item 2>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 2>

<item 3>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 3>

<item 4>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 4>

<item 5>
Margaret McWade
Two years after performing in her last movie, Margaret McWade died on April 1, 1956, in Los Angeles at the age of 83. She was buried in her hometown of Chicago,
Illinois, in the Rosehill Cemetery.
</item 5>

<item 6>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 6>

<item 7>
Fleur Adcock
Fleur Adcock; the oldest of two sisters; was born in Papakura by Cyril John Adcock and Irene Robinson Adcock. She spent eight (8) years in England. Marilyn
Duckworth; her sibling is the novelist. Fleur Adcock studied Classics at Victoria University of Wellington, graduating with an MA. She worked as an assistant
lecturer and later an assistant librarian at the University of Otago in Dunedin until 1962. She was married to two famous New Zealand literary personalities. In
August 1952, she married Alistair Campbell (divorced 1958). Then in February 1962 she married Barry Crump, divorcing in 1963.
</item 7>

<item 8>
Margaret Keyes
Margaret Naumann Keyes (March 4, 1918 – October 14, 2015) was an American academic and heritage preserver. She was a professor of Home Economics at the
University of Iowa and is a nationally recognized leader in the field of heritage conservation, best known for her work to preserve the Iowa Old Capitol
Building.
</item 8>

<item 9>
Margaret Doherty
Margaret Doherty (born c. 1951) is an American politician and a Democratic member of the Oregon House of Representatives representing District 35 since her
September 21, 2009 appointment by Multnomah and Washington County Commissioners to fill the vacancy caused by the resignation of Larry Galizio.
</item 9>

<item 10>
Margaret Mayo (playwright)
Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and
screenwriter.
</item 10>
=== END ITEM id=5a0ed3df2c110a74 ===

=== ITEM id=9729c9308ac0dceb ===
Gold sentences and facts:
Sentence 0: WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
  Fact 0.0: WOCA is a commercial radio station in Ocala, Florida.
  Fact 0.1: WOCA broadcasts to the Ocala area on 1370 AM.
  Fact 0.2: WOCA broadcasts a variety of syndicated and conservative-leaning programs.
  Fact 0.3: WOCA broadcasts 'The Glenn Beck Program' each weekday.
  Fact 0.4: WOCA broadcasts 'The Clark Howard Show' each weekday.
  Fact 0.5: WOCA broadcasts Fox Sports Radio on weekends.
  Fact 0.6: The station also produces shows for a number of local commentators.
  Fact 0.7: WOCA signed on November 19, 1957 as WHYS.
  Fact 0.8: In 1959, WOCA's call letters were changed to WKOS.
  Fact 0.9: In 1965, the station adopted a Top 40 format as WWKE.
  Fact 0.10: The station then switched to the current call letters, WOCA, in 1983.
Sentence 1: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 1.0: Ocala is a city located in Northern Florida.
  Fact 1.1: As of the 2013 census, Ocala's population, estimated by the United States Census Bureau, was 57,468.
  Fact 1.2: Ocala is the 45th most populated city in Florida.

Retrieved items:
<item 1>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 1>

<item 2>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 2>

<item 3>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 3>

<item 4>
WOCA
WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and
conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also
produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the
station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
</item 4>

<item 5>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 5>

<item 6>
WIOD
WIOD (610 AM) is a talk radio-formatted radio station in Miami, Florida, owned by iHeartMedia. Its studios are located at the iHeart Broadcasting Complex in
Miramar and the transmitter site is in North Bay Village next to studios and offices of FOX Television affiliate WSVN. Most of WIOD's weekday schedule is made
up of nationally syndicated talk programs, including Rush Limbaugh, Sean Hannity, Glenn Beck and George Noory. A weekday morning news-talk program is hosted by
Jimmy Cefalo.
</item 6>

<item 7>
Alafaya, Florida
Alafaya is a census-designated place and unincorporated area in Orange County, Florida, United States. The population was 78,113 at the 2010 census. It is part
of the Orlando–Kissimmee–Sanford, Florida Metropolitan Statistical Area. It is most known for the Waterford Lakes Town Center, a commercial outlet with various
shops.
</item 7>

<item 8>
Wright, Florida
Wright is a census-designated place (CDP) in Okaloosa County, Florida, United States. The population was 23,127 at the 2010 United States Census. It is part of
the Fort Walton Beach–Crestview–Destin Metropolitan Statistical Area.
</item 8>

<item 9>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 9>

<item 10>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 10>

<item 11>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 11>

<item 12>
WaterColor, Florida
WaterColor is an unincorporated master-planned community located in Seagrove Beach on the Northwest Gulf Coast of Florida, United States near Destin. This
Southern resort and residential community was planned by Cooper, Robertson & Partners, under the direction of The St. Joe Company. The St. Joe Company has owned
the land since 1927. WaterColor is located in Walton County.
</item 12>

<item 13>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 13>

<item 14>
WGGG
WGGG is a commercial radio station in Gainesville, Florida, broadcasting to the Gainesville-Ocala, Florida area on 1230 AM. WGGG is the NBC Sports Radio
affiliate for Gainesville; additionally, it broadcasts local content provided by Ocala station WMOP, owned by the same company and co-marketed together with
WGGG as "Florida Sports Talk".
</item 14>

<item 15>
Lacoochee, Florida
Lacoochee is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 1,345 at the 2000 census.
</item 15>

<item 16>
West DeLand, Florida
West DeLand is a census-designated place (CDP) in Volusia County, Florida, United States. The population was 3,535 at the 2010 census.
</item 16>

<item 17>
WMOP
WMOP is a commercial radio station in Ocala, Florida, broadcasting to the Gainesville-Ocala, Florida area on 900 AM. WMOP is the FOX Sports Radio affiliate for
Ocala; additionally, it produces local content which is also broadcast on Gainesville station WGGG, owned by the same company and co-marketed together with WMOP
as "Florida Sports Talk Radio". WMOP originally signed on in 1953. The current sports format began in 1996.
</item 17>

<item 18>
Ocala, Florida
Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau,
was 57,468, making it the 45th most populated city in Florida.
</item 18>

<item 19>
WGLF
WGLF (104.1 FM) is a classic hits radio station in the Tallahassee, Florida, market owned by Cumulus Licensing LLC. Its studios are located in the westside of
Tallahassee and its transmitter is based east of the city near Lloyd, Florida.
</item 19>

<item 20>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 20>
=== END ITEM id=9729c9308ac0dceb ===

=== ITEM id=ae75079f331b8ccd ===
Gold sentences and facts:
Sentence 0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that formed the Earth.
  Fact 0.0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites.
  Fact 0.1: Planetary geologists were long unable to obtain reference values for the isotope ratios in the Sun.
  Fact 0.2: The isotope ratios in the Sun are believed to be the same as those of the primordial solar nebula.
  Fact 0.3: Analysis of a silicon wafer exposed to the solar wind and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than the Earth.
  Fact 0.4: The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of the dust grains that formed the Earth.
Sentence 1: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 1.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System.
  Fact 1.1: Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center.
  Fact 1.2: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 1.3: At least in the medieval world, Aristarchus's Heliocentrism attracted little attention.
  Fact 1.4: Aristarchus's Heliocentrism possibly attracted little attention because of the loss of scientific works of the Hellenistic Era.

Retrieved items:
<item 1>
Jupiter
Jupiter has been called the Solar System's vacuum cleaner, because of its immense gravity well and location near the inner Solar System. It receives the most
frequent comet impacts of the Solar System's planets. It was thought that the planet served to partially shield the inner system from cometary bombardment.
However, recent computer simulations suggest that Jupiter does not cause a net decrease in the number of comets that pass through the inner Solar System, as its
gravity perturbs their orbits inward roughly as often as it accretes or ejects them. This topic remains controversial among scientists, as some think it draws
comets towards Earth from the Kuiper belt while others think that Jupiter protects Earth from the alleged Oort cloud. Jupiter experiences about 200 times more
asteroid and comet impacts than Earth.A 1997 survey of early astronomical records and drawings suggested that a certain dark surface feature discovered by
astronomer Giovanni Cassini in 1690 may have been an impact scar. The survey initially produced eight more candidate sites as potential impact observations that
he and others had recorded between 1664 and 1839. It was later determined, however, that these candidate sites had little or no possibility of being the results
of the proposed impacts.More recent discoveries include the following:
</item 1>

<item 2>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 2>

<item 3>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 3>

<item 4>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 4>

<item 5>
Oxygen
Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often
given priority because his work was published first. The name oxygen was coined in 1777 by Antoine Lavoisier, whose experiments with oxygen helped to discredit
the then-popular phlogiston theory of combustion and corrosion. Its name derives from the Greek roots ὀξύς oxys, "acid", literally "sharp", referring to the
sour taste of acids and -γενής -genes, "producer", literally "begetter", because at the time of naming, it was mistakenly thought that all acids required oxygen
in their composition. Common uses of oxygen includes the production cycle of steel, plastics and textiles, brazing, welding and cutting of steels and other
metals, rocket propellant, in oxygen therapy and life support systems in aircraft, submarines, spaceflight and diving.
</item 5>

<item 6>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 6>

<item 7>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 7>

<item 8>
WASP-12
In 2008, the extrasolar planet WASP-12b was discovered orbiting WASP-12 by the transit method. Its high carbon-to-oxygen ratio indicates that rocky planets that
might have formed in the star system; it may be a carbon planet.
</item 8>

<item 9>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 9>

<item 10>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 10>
=== END ITEM id=ae75079f331b8ccd ===

=== ITEM id=1b35c2e45f7a1628 ===
Gold sentences and facts:
Sentence 0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 0.0: The Nintendo Entertainment System (NES) is an 8-bit home video game console.
  Fact 0.1: The NES was developed and manufactured by Nintendo.
  Fact 0.2: The NES was initially released in Japan as the Family Computer (also known as Famicom, abbreviated FC) on July 15, 1983.
  Fact 0.3: The NES was later released in North America during 1985.
  Fact 0.4: The NES was later released in Europe during 1986.
  Fact 0.5: The NES was released in Australia in 1987.
  Fact 0.6: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 0.7: In South Korea, the Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 0.8: The NES was succeeded by the Super Nintendo Entertainment System.
Sentence 1: Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
  Fact 1.0: Drac's Night Out is the title of an unreleased video game.
  Fact 1.1: Drac's Night Out was developed by Mark Lesser and Rex Bradford of Microsmiths.
  Fact 1.2: Drac's Night Out was produced for the Nintendo Entertainment System.
  Fact 1.3: The Drac's Night Out game featured the sponsorship of the Reebok Pump shoe.
Sentence 2: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 2.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 2.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 2.2: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis, respectively.
  Fact 2.3: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 2.4: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 2.5: It took several years for Sega's system to become successful.
  Fact 2.6: Nintendo executives were in no rush to design a new system.
  Fact 2.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.

Retrieved items:
<item 1>
Dracula Unleashed
Dracula Unleashed is a 1993 video game created by ICOM Simulations and published by Viacom New Media for the Sega CD, Apple Macintosh and DOS platforms.
</item 1>

<item 2>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 2>

<item 3>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 3>

<item 4>
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 4>

<item 5>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 5>

<item 6>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 6>

<item 7>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 7>

<item 8>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 8>

<item 9>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 9>

<item 10>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 10>
=== END ITEM id=1b35c2e45f7a1628 ===
