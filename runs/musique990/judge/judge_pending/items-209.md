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

=== ITEM id=60e844e3a1eea1b5 ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Neighboring districts, listed clockwise from the west, are Anhalt-Bitterfeld, Dessau-Roßlau, Potsdam-Mittelmark, Teltow-Fläming, Elbe-Elster and Nordsachsen.
  Fact 0.2: Dessau-Roßlau is a district-free city.
  Fact 0.3: Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster are districts in Brandenburg.
  Fact 0.4: Nordsachsen is a district in the Free State of Saxony.
Sentence 1: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 1.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 1.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 1.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 1.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 1.4: Special attention is given to the assertion that Luther, some three hundred years before the 1854 dogmatization of the Immaculate Conception by Pope Pius IX, was a firm adherent of that view.
  Fact 1.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 1.6: The Immaculate Conception was undefined in the Church at that time.
  Fact 1.7: The others maintain that Luther kept maintaining the sinlessness of Mary throughout her life.
  Fact 1.8: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 1.9: Luther later stated that the Bible did not say anything about the Assumption and he stopped celebrating its feast.
  Fact 1.10: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 1.11: Luther preached, taught, and argued about the veneration of Mary throughout his career as a priest-professor-reformer.
  Fact 1.12: Luther's veneration of Mary ranged in verbosity from childlike piety to sophisticated polemics.
  Fact 1.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 1.14: While revering Mary, Luther came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 1.15: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 1.16: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation came to incorporate complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation came to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Other factors included the Western Schism that eroded loyalty to the Papacy.
  Fact 2.10: Other factors included the perceived corruption of the Roman Curia.
  Fact 2.11: Other factors included the impact of humanism.
  Fact 2.12: Other factors included the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained (hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being recognized as worthy of being ordained just before their ordination as permanent deacons.
  Fact 3.0: Candidacy is a rite which takes place during Roman Catholic seminary formation.
  Fact 3.1: Through Candidacy, the Church recognizes the seminarian as worthy of being ordained.
  Fact 3.2: A seminarian who goes through Candidacy becomes a 'candidate' for ordination to the priesthood.
  Fact 3.3: Permanent deacons in the Roman Catholic Church also go through Candidacy.
  Fact 3.4: Permanent deacons are recognized as worthy of being ordained through Candidacy just before their ordination as permanent deacons.

Retrieved items:
<item 1>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 1>

<item 2>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 2>

<item 3>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 3>

<item 4>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 4>

<item 5>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 5>

<item 6>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 6>

<item 7>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 7>

<item 8>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 8>

<item 9>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 9>

<item 10>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 10>

<item 11>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 11>

<item 12>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 12>

<item 13>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 13>

<item 14>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 14>

<item 15>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 15>

<item 16>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 16>

<item 17>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 17>

<item 18>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 18>

<item 19>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 19>

<item 20>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 20>

<item 21>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 21>

<item 22>
Roman Catholic Diocese of San Luis
The Roman Catholic Diocese of San Luis, is located in the city of San Luis, capital city of San Luis Province in the Cuyo region of Argentina.
</item 22>

<item 23>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 23>

<item 24>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 24>

<item 25>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 25>

<item 26>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 26>

<item 27>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 27>

<item 28>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 28>

<item 29>
Presbyterianism
The biggest Presbyterian church is the National Presbyterian Church in Mexico (Iglesia Nacional Presbiteriana de México), which has around 2,500,000 members and
associates and 3000 congregations, but there are other small denominations like the Associate Reformed Presbyterian Church in Mexico which was founded in 1875
by the Associate Reformed Church in North America. The Independent Presbyterian Church and the Presbyterian Reformed Church in Mexico, the National Conservative
Presbyterian Church in Mexico are existing churches in the Reformed tradition.
</item 29>

<item 30>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 30>

<item 31>
Dominican Order
The spiritual tradition of Dominic's Order is punctuated not only by charity, study and preaching, but also by instances of mystical union. The Dominican
emphasis on learning and on charity distinguishes it from other monastic and mendicant orders. As the order first developed on the European continent, learning
continued to be emphasized by these friars and their sisters in Christ. These religious also struggled for a deeply personal, intimate relationship with God.
When the order reached England, many of these attributes were kept, but the English gave the order additional, specialized characteristics. This topic is
discussed below.
</item 31>

<item 32>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 32>

<item 33>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 33>

<item 34>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 34>

<item 35>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 35>

<item 36>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 36>

<item 37>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 37>

<item 38>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 38>

<item 39>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 39>

<item 40>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 40>

<item 41>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 41>

<item 42>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 42>

<item 43>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 43>

<item 44>
Holy Name Cathedral (Steubenville, Ohio)
Holy Name Cathedral is a Catholic cathedral in Steubenville, Ohio, United States. It is the seat of the Diocese of Steubenville.
</item 44>

<item 45>
History of the Rosary
From the 16th to the early 20th century, the structure of the rosary remained essentially unchanged. There were 15 mysteries, one for each of the 15 decades. In
the 20th century the addition of the Fatima Prayer to the end of each decade became popular. After Vatican Council II, Msgr. Annibale Bugnini, architect of the
liturgical reform, proposed further changes to the structure of the Rosary, but Pope Paul VI refused to implement the proposal on the grounds that changing such
a well - established and popular devotion would unsettle the piety of the faithful and show a lack of reverence for an ancient practice. There were thus no
other changes until 2002 when John Paul II instituted five new Luminous Mysteries. In the 17th century, the Rosary began to appear as an element in key pieces
of Roman Catholic Marian art. Key examples include Murrillo's Madonna with the Rosary at the Museo del Prado in Spain, and the statue of Madonna with Rosary at
the church of San Nazaro Maggiore in Milan.
</item 45>

<item 46>
Bacarra Church
Bacarra Church is a Roman Catholic church located in the municipality of Bacarra, Ilocos Norte, Philippines under the jurisdiction of the Roman Catholic Diocese
of Laoag. The church was founded by the Augustinians, who dedicated it to St. Andrew.
</item 46>

<item 47>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 47>

<item 48>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 48>

<item 49>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 49>

<item 50>
Candidacy
Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained
(hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being
recognized as worthy of being ordained just before their ordination as permanent deacons.
</item 50>
=== END ITEM id=60e844e3a1eea1b5 ===

=== ITEM id=e44df061ba84eb77 ===
Gold sentences and facts:
Sentence 0: Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or 850 to 852.
  Fact 0.0: Aleran was the Count of Barcelona from 848 to 852.
  Fact 0.1: Aleran was also Count of Empúries and Roussillon.
  Fact 0.2: Aleran was also Margrave of Septimania together with Isembart from 849 or 850 to 852.
Sentence 1: Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats. They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the Florida Legislative Council on February 9, 1832.
  Fact 1.0: Spain ceded Florida to the British in 1763 after the French and Indian War.
  Fact 1.1: After the cession, the British constructed the King's Road connecting St. Augustine to Georgia.
  Fact 1.2: The King's Road crossed the St. Johns River at a narrow point.
  Fact 1.3: The Seminole called that crossing Wacca Pilatka.
  Fact 1.4: The British called that crossing the Cow Ford or Cowford.
  Fact 1.5: The names Wacca Pilatka and Cow Ford ostensibly reflect the fact that cattle were brought across the river there.
  Fact 1.6: The British introduced the cultivation of sugar cane, indigo and fruits.
  Fact 1.7: The British introduced the export of lumber.
  Fact 1.8: As a result, the northeastern Florida area prospered economically more than it had under the Spanish.
  Fact 1.9: Britain ceded control of the territory back to Spain in 1783, after its defeat in the American Revolutionary War.
  Fact 1.10: The settlement at the Cow Ford continued to grow after 1783.
  Fact 1.11: Spain ceded the Florida Territory to the United States in 1821.
  Fact 1.12: After 1821, American settlers on the north side of the Cow Ford decided to plan a town.
  Fact 1.13: The American settlers laid out the streets and plats of the town.
  Fact 1.14: The settlers named the town Jacksonville, after Andrew Jackson.
  Fact 1.15: Isaiah D. Hart led residents who wrote a charter for a town government.
  Fact 1.16: The Florida Legislative Council approved that charter on February 9, 1832.
Sentence 2: Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or naval station but did rise to the highest rank in the Navy.
  Fact 2.0: Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe.
  Fact 2.1: The invasions took place during the French Revolutionary Wars.
  Fact 2.2: When William Cornwallis assumed command of the blockade of Brest, Nugent was selected to serve as Cornwallis's Captain of the Fleet.
  Fact 2.3: Nugent's service as Captain of the Fleet took place during the Napoleonic Wars.
  Fact 2.4: Nugent never commanded any fleet or naval station.
  Fact 2.5: Nugent did rise to the highest rank in the Navy.
Sentence 3: There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain: Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the Castilians, seen by one author as a re-enactment of the Spanish Civil War.
  Fact 3.0: There is often a fierce rivalry between the two strongest teams in a national league.
  Fact 3.1: This rivalry is particularly the case in La Liga.
  Fact 3.2: In La Liga, the game between Barcelona and Real Madrid is known as El Clásico.
  Fact 3.3: From the start of national competitions, the clubs were seen as representatives of two rival regions in Spain: Catalonia and Castile.
  Fact 3.4: The clubs were also seen as representatives of the two cities.
  Fact 3.5: The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and Castilians.
  Fact 3.6: One author saw the rivalry as a re-enactment of the Spanish Civil War.

Retrieved items:
<item 1>
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 1>

<item 2>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 2>

<item 3>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 3>

<item 4>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 4>

<item 5>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 5>

<item 6>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 6>

<item 7>
Napoleon
Unhappy with this change of policy by the Portuguese government, Napoleon sent an army to invade Portugal. On 17 October 1807, 24,000 French troops under
General Junot crossed the Pyrenees with Spanish cooperation and headed towards Portugal to enforce Napoleon's orders. This attack was the first step in what
would eventually become the Peninsular War, a six-year struggle that significantly sapped French strength. Throughout the winter of 1808, French agents became
increasingly involved in Spanish internal affairs, attempting to incite discord between members of the Spanish royal family. On 16 February 1808, secret French
machinations finally materialized when Napoleon announced that he would intervene to mediate between the rival political factions in the country. Marshal Murat
led 120,000 troops into Spain and the French arrived in Madrid on 24 March, where wild riots against the occupation erupted just a few weeks later. Napoleon
appointed his brother, Joseph Bonaparte, as the new King of Spain in the summer of 1808. The appointment enraged a heavily religious and conservative Spanish
population. Resistance to French aggression soon spread throughout the country.
</item 7>

<item 8>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 8>

<item 9>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 9>

<item 10>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 10>

<item 11>
Battle of Olustee
The Battle of Olustee or Battle of Ocean Pond was fought in Baker County, Florida on February 20, 1864, during the American Civil War. It was the only major
battle fought in Florida during the war.
</item 11>

<item 12>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 12>

<item 13>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 13>

<item 14>
Charlotte Rangers
The Charlotte Rangers, based in Port Charlotte, Florida, were an American minor league baseball team that existed from 1987 through 2002. The team played at
Charlotte County Stadium as a Class A Florida State League affiliate of the Texas Rangers, who at the time made their spring training base in Port Charlotte.
</item 14>

<item 15>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 15>

<item 16>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 16>

<item 17>
Anglo-Spanish War (1585–1604)
The Anglo - Spanish War (1585 -- 1604) was an intermittent conflict between the kingdoms of Spain and England that was never formally declared. The war was
punctuated by widely separated battles, and began with England's military expedition in 1585 to the Netherlands under the command of the Earl of Leicester in
support of the resistance of the States General to Spanish Habsburg rule.
</item 17>

<item 18>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 18>

<item 19>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 19>

<item 20>
Battle of María
The Battle of María (15 June 1809) saw a small Spanish army led by Joaquín Blake y Joyes face an Imperial French corps under Louis Gabriel Suchet. After an
inconclusive contest earlier in the day, Suchet's cavalry made a decisive charge that resulted in a French victory. Though the Spanish right wing was crushed,
the rest of Blake's army got away in fairly good order after abandoning most of its artillery. María de Huerva is located southwest of Zaragoza, Spain. The
action occurred during the Peninsular War which was part of the larger struggle known as the Napoleonic Wars.
</item 20>

<item 21>
Montevideo
The State Railways Administration of Uruguay (AFE) operates three commuter rail lines, namely the Empalme Olmos, San Jose and Florida. These lines operate to
major suburban areas of Canelones, San José and Florida. Within the Montevideo city limits, local trains stop at Lorenzo Carnelli, Yatai (Step Mill), Sayago,
Columbus (line to San Jose and Florida), Peñarol and Manga (line Empalme Olmos) stations. The historic 19th century General Artigas Central Station located in
the neighbourhood of Aguada, six blocks from the central business district, was abandoned 1 March 2003 and remains closed. A new station, 500 metres (1,600 ft)
north of the old one and part of the Tower of Communications modern complex, has taken over the rail traffic.
</item 21>

<item 22>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 22>

<item 23>
Charles Edmund Nugent
Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis
assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or
naval station but did rise to the highest rank in the Navy.
</item 23>

<item 24>
Naples, Florida
Naples is a city in Collier County, Florida, United States. As of 2015, the city's population was about 20,600. Naples is a principal city of the Naples - Marco
Island, Florida Metropolitan Statistical Area, which had a population of about 322,000 as of 2015. Naples is one of the wealthiest cities in the United States,
with the sixth highest per capita income in the country, and the second highest proportion of millionaires per capita in the US. Real estate is among the most
expensive in the country, with houses for sale in excess of $40 million.
</item 24>

<item 25>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 25>

<item 26>
David Fagen
A native of Tampa, Florida, USA, David Fagen (1875-?) was an African-American soldier who defected during the Philippine-American War. He acquired the rank of
Captain in the Philippine Revolutionary Army.
</item 26>

<item 27>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 27>

<item 28>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 28>

<item 29>
French Algeria
Shortly after Louis Philippe's constitutional monarchy was overthrown in the revolution of 1848, the new government of the Second Republic ended Algeria's
status as a colony and declared in the 1848 Constitution the occupied lands an integral part of France. Three civil territories -- Alger, Oran, and Constantine
-- were organized as Departments of France (local administrative units) under a civilian government. This made them a part of France proper as opposed to a
colony. For the first time, French citizens in the civil territories elected their own councils and mayors; Muslims had to be appointed, could not hold more
than one - third of council seats, and could not serve as mayors or assistant mayors. The administration of territories outside the zones settled by colons
remained under the French Army. Local Muslim administration was allowed to continue under the supervision of French Army commanders, charged with maintaining
order in newly pacified regions, and the bureaux arabes. Theoretically, these areas were closed to European colonization.
</item 29>

<item 30>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 30>

<item 31>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 31>

<item 32>
Mexican War of Independence
On September 27, 1821 the Army of the Three Guarantees entered Mexico City, and the following day Iturbide proclaimed the independence of the Mexican Empire, as
New Spain was henceforth to be called. The Treaty of Córdoba was not ratified by the Spanish Cortes. Iturbide included a special clause in the treaty that left
open the possibility for a criollo monarch to be appointed by a Mexican congress if no suitable member of the European royalty would accept the Mexican crown.
Half of the new government employees appointed were Iturbide's followers.
</item 32>

<item 33>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 33>

<item 34>
Second Seminole War
The Second Seminole War, also known as the Florida War, was a conflict from 1835 to 1842 in Florida between various groups of Native Americans collectively
known as Seminoles and the United States, part of a series of conflicts called the Seminole Wars. The Second Seminole War, often referred to as the Seminole
War, is regarded as ``the longest and most costly of the Indian conflicts of the United States. ''
</item 34>

<item 35>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 35>

<item 36>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 36>

<item 37>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 37>

<item 38>
Alafaya, Florida
Alafaya is a census-designated place and unincorporated area in Orange County, Florida, United States. The population was 78,113 at the 2010 census. It is part
of the Orlando–Kissimmee–Sanford, Florida Metropolitan Statistical Area. It is most known for the Waterford Lakes Town Center, a commercial outlet with various
shops.
</item 38>

<item 39>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 39>

<item 40>
A Coruña Airport
A Coruña Airport , formerly known as Alvedro Airport, is the airport serving the Galician city of A Coruña in northwestern Spain. The airport is located in the
municipality of Culleredo, approximately from the city center. It is a part of the network of airports managed by Aena, a Spanish state-owned company
responsible for airport management. Air traffic control is provided by Ferronats. In 2014, 988,834 passengers used the airport.
</item 40>

<item 41>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 41>

<item 42>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 42>

<item 43>
Spanish–American War
President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain
independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a
blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a
state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to
Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and
continued to occupy Cuba.
</item 43>

<item 44>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 44>

<item 45>
El Clásico
Real Madrid leads the head to head results in competitive matches with 95 wins to Barcelona's 91, while Barcelona leads in total matches with 111 wins to Real
Madrid's 99. Along with Athletic Bilbao, they are the only clubs in La Liga to have never been relegated.
</item 45>

<item 46>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 46>

<item 47>
Alain Gustave
Alain Gustave (born October 5, 1986) is a Haitian soccer player who currently plays for Sevilla FC Puerto Rico of the Puerto Rico Soccer League. He also plays
for the Haiti national football team.
</item 47>

<item 48>
Real Madrid CF
Real Madrid Club de Fútbol (Spanish pronunciation: [reˈal maˈðɾið ˈkluβ ðe ˈfuðβol] (listen), meaning Royal Madrid Football Club), commonly referred to as Real
Madrid, is a Spanish professional football club based in Madrid.
</item 48>

<item 49>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 49>

<item 50>
French and Indian War
The outcome was one of the most significant developments in a century of Anglo - French conflict. France ceded to Great Britain its territory east of the
Mississippi. It ceded French Louisiana west of the Mississippi River (including New Orleans) to its ally Spain in compensation for Spain's loss to Britain of
Florida. (Spain had ceded Florida to Britain in exchange for the return of Havana, Cuba.) France's colonial presence north of the Caribbean was reduced to the
islands of Saint Pierre and Miquelon, confirming Great Britain's position as the dominant colonial power in eastern North America.
</item 50>
=== END ITEM id=e44df061ba84eb77 ===
