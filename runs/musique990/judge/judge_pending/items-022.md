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

=== ITEM id=441ec9b87b4cedae ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther made harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Martin Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Martin Luther adhered to the dogmas of the church.
  Fact 0.3: Martin Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Martin Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Martin Luther was a firm adherent of the Immaculate Conception view.
  Fact 0.6: Martin Luther was a firm adherent of the Immaculate Conception view some three hundred years before its dogmatization.
  Fact 0.7: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 0.8: Others maintain that Martin Luther in later years changed his position on the Immaculate Conception.
  Fact 0.9: The Immaculate Conception was undefined in the Church at that time.
  Fact 0.10: Martin Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.11: Early in his life, for Martin Luther the Assumption of Mary was an understood fact.
  Fact 0.12: Martin Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.13: Martin Luther stopped celebrating the feast of the Assumption.
  Fact 0.14: Martin Luther believed that Mary and the saints live on after death.
  Fact 0.15: Throughout his career as a priest-professor-reformer, Martin Luther preached about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.16: Martin Luther argued about the veneration of Mary throughout his career.
  Fact 0.17: Martin Luther taught about the veneration of Mary throughout his career.
  Fact 0.18: Martin Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.19: Martin Luther's views on Mary have consequences for liturgy and piety.
  Fact 0.20: Martin Luther revered Mary.
  Fact 0.21: Martin Luther criticized the "Papists" for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 0.22: Martin Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.23: Martin Luther considered the Roman Catholic practice of making intercessory requests to Mary and other departed saints to be idolatry.
  Fact 0.24: Martin Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.25: The sermon was preached at Wittenberg only a month before Martin Luther's death.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 1.1: Jan Hus, Peter Waldo, and John Wycliffe made earlier attempts to reform the Catholic Church.
  Fact 1.2: Martin Luther is widely acknowledged to have started the Reformation.
  Fact 1.3: Martin Luther started the Reformation with the Ninety-five Theses.
  Fact 1.4: Martin Luther began by criticising the sale of indulgences.
  Fact 1.5: Martin Luther insisted that the Pope had no authority over purgatory.
  Fact 1.6: Martin Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.7: The Protestant Reformation came to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.8: The Protestant Reformation came to incorporate the belief that faith in Jesus, not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.9: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 1.10: Many other factors played a part in the Reformation.
  Fact 1.11: The rise of nationalism was a factor in the Reformation.
  Fact 1.12: The Western Schism eroded loyalty to the Papacy.
  Fact 1.13: The perceived corruption of the Roman Curia was a factor in the Reformation.
  Fact 1.14: The impact of humanism was a factor in the Reformation.
  Fact 1.15: The new learning of the Renaissance questioned much traditional thought.
Sentence 2: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 2.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 2.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 2.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 2.3: Potsdam-Mittelmark is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.4: Teltow-Fläming is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.5: Elbe-Elster is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.6: Nordsachsen is a neighboring district of Wittenberg in the Free State of Saxony.
  Fact 2.7: The neighboring districts are listed clockwise from the west.
Sentence 3: The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
  Fact 3.0: Bernhard Lichtenberg lived from 3 December 1875 to 5 November 1943.
  Fact 3.1: Bernhard Lichtenberg was a German Roman Catholic priest.
  Fact 3.2: Bernhard Lichtenberg was a German Roman Catholic theologian.
  Fact 3.3: Bernhard Lichtenberg died while in the custody of forces of the Third Reich.
  Fact 3.4: Bernhard Lichtenberg has been awarded the title of Righteous among the Nations.
  Fact 3.5: Bernhard Lichtenberg has been beatified by the Catholic Church.

Retrieved items:
<item 1>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 1>

<item 2>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 2>

<item 3>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 3>

<item 4>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 4>

<item 5>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 5>

<item 6>
Beringer's Lying Stones
Beringer's Lying Stones ("Lügensteine") are pieces of limestone carved into the shape of various animals, discovered in 1725 by Professor Johann Bartholomeus
Adam Beringer, Dean of the Faculty of Medicine at the University of Würzburg. Beringer believed them to be fossils, and because some of them also bore the name
of God in Hebrew, suggested that they might be of divine origin. In fact, he was the victim of a hoax, perpetrated on him by his colleagues ex-Jesuit J. Ignatz
Roderick, Professor of Geography and Mathematics, and Johann Georg von Eckhart, privy counselor and university librarian. Upon discovering the truth, Beringer
took his hoaxers to court, and the scandal that followed left all three of them in disgrace.
</item 6>

<item 7>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 7>

<item 8>
Kornelis Heiko Miskotte
Kornelis Heiko Miskotte (September 23, 1894 in Utrecht – August 31, 1976 in Voorst) was a Dutch Protestant theologian and a representative of dialectical
theology.
</item 8>

<item 9>
Laisvės alėja
Laisvės Alėja (literally Liberty Boulevard or Liberty Avenue) is a prominent pedestrian street in the city of Kaunas, Lithuania. It stretches between the
St. Michael the Archangel's Byzantine-style church to the Central Post Office and Tadas Ivanauskas Zoological Museum, around the Kaunas Old Town, the oldest
section of Kaunas. For a long time it was the main commercial district of Kaunas.
</item 9>

<item 10>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 10>

<item 11>
Michel de Klerk
Michel de Klerk (24 November 1884, Amsterdam – 24 November 1923, Amsterdam) was a Dutch architect. Born to a Jewish family, he was one of the founding
architects of the movement Amsterdam School (Expressionist architecture). Early in his career he worked for other architects, including Eduard Cuypers. For a
while, he also employed the Indonesian-born Liem Bwan Tjie, who would later become his country's pioneering proponent of the Amsterdam School and modern
architecture. Of his many outstanding designs, very few have actually been built. One of his finest completed buildings is 'Het Schip' (The Ship) in the
Amsterdam district of Spaarndammerbuurt.
</item 11>

<item 12>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 12>

<item 13>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 13>

<item 14>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 14>

<item 15>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 15>

<item 16>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 16>

<item 17>
Erfurt Cathedral
Erfurt Cathedral (, officially "Hohe Domkirche St. Marien zu Erfurt", English: Cathedral Church of St Mary at Erfurt), also known as St Mary's Cathedral, is the
largest and oldest church building in the Thuringian city of Erfurt, central Germany. It is the episcopal seat of the Roman Catholic Diocese of Erfurt. The
cathedral was mainly built in the International Gothic style and is located on a hillside overlooking the main town square (, Cathedral Square). Former German
names include and .
</item 17>

<item 18>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 18>

<item 19>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 19>

<item 20>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 20>

<item 21>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 21>

<item 22>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 22>

<item 23>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 23>

<item 24>
Ludwig von Lahnstein
Ludwig von Lahnstein is a fictional character of the German soap opera "Verbotene Liebe (Forbidden Love)". The character is played by actor Krystian Martinek.
He appeared from 22 December 2009 to the character's death on 23 April 2013.
</item 24>

<item 25>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 25>

<item 26>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 26>

<item 27>
Rolf Jähnichen
Rolf Jähnichen joined the Christian Democratic Union (East Germany) in 1981. (Unlike its west German counterpart, the East German CDU, as part of the country's
National Front alliance was effectively controlled by the country's ruling SED party.) Between 1984 and 1989 Jähnichen was a member of the local council in his
hometown of , on the edge of Leipzig. Between 1989 and 1990 he was a member of the CDU party executive.
</item 27>

<item 28>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 28>

<item 29>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 29>

<item 30>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 30>

<item 31>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 31>

<item 32>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 32>

<item 33>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 33>

<item 34>
Dominican Order
The spiritual tradition of Dominic's Order is punctuated not only by charity, study and preaching, but also by instances of mystical union. The Dominican
emphasis on learning and on charity distinguishes it from other monastic and mendicant orders. As the order first developed on the European continent, learning
continued to be emphasized by these friars and their sisters in Christ. These religious also struggled for a deeply personal, intimate relationship with God.
When the order reached England, many of these attributes were kept, but the English gave the order additional, specialized characteristics. This topic is
discussed below.
</item 34>

<item 35>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 35>

<item 36>
Hans Modrow
Hans Modrow (; born 27 January 1928) is a German left-wing politician, best known as the last communist premier of East Germany and the country's "de facto"
leader from 1989 to 1990. He was convicted of electoral fraud by the Dresden District Court in 1995. He is currently the honorary Chairman of the Left Party.
</item 36>

<item 37>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 37>

<item 38>
Reicholzheim
Reicholzheim is a town in Baden-Württemberg in Germany. It is located in the Tauber valley at the foothills of the Odenwald and the quiet forests of the
Spessart on the banks of the Tauber river near the mouth of the Tauber into the Main river. Reicholzheim had 1,450 inhabitants in 2003.
</item 38>

<item 39>
Joseph Lalor
Joseph Lalor (1811 – 18 August 1886) was a pioneering Irish mental health administrator and a reforming superintendent of the Richmond District Asylum for 29
years (1857–1886).
</item 39>

<item 40>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 40>

<item 41>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 41>

<item 42>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 42>

<item 43>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 43>

<item 44>
Fourth Church of Christ, Scientist (San Francisco, California)
The former Fourth Church of Christ, Scientist, now known as the Internet Archive, is a historic Christian Science church building located at 300 Funston Avenue,
corner of Clement Street, in the Richmond District of San Francisco, California. Built in 1923, it was designed by noted San Francisco architect Carl Werner in
the Classical Revival style of architecture.
</item 44>

<item 45>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 45>

<item 46>
Brendlorenzen
Brendlorenzen is a suburb of the town of Bad Neustadt an der Saale in the district of Unterfranken in Bavaria, Germany. The village is stretching along a single
main street for more than two kilometers. Its length is due to the growing together of originally two separate villages called Brend and Lorenzen. The latter
name is derived from the chapel of the same name, which is dedicated to Saint Lawrence (Lorenzo). Brend comes from the tributary of the same name, in whose
valley the place is located. Brendlorenzen has approximately 4500 residents with several new housing development sites spreading onto the surrounding farm land.
</item 46>

<item 47>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 47>

<item 48>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 48>

<item 49>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 49>

<item 50>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 50>

<item 51>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 51>

<item 52>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 52>

<item 53>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 53>

<item 54>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 54>

<item 55>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 55>

<item 56>
Szlachta
Prior to the Reformation, the Polish nobility were mostly either Roman Catholic or Orthodox with a small group of Muslims. Many families, however, soon adopted
the Reformed faiths. After the Counter-Reformation, when the Roman Catholic Church regained power in Poland, the nobility became almost exclusively Catholic,
despite the fact that Roman Catholicism was not the majority religion in Commonwealth (the Catholic and Orthodox churches each accounted for some 40% of all
citizens population, with the remaining 20% being Jews or members of Protestant denominations). In the 18th century, many followers of Jacob Frank joined the
ranks of Jewish-descended Polish gentry. Although Jewish religion wasn't usually a pretext to block or deprive of noble status, some laws favoured religious
conversion from Judaism to Christianity (see: Neophyte) by rewarding it with ennoblement.
</item 56>

<item 57>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 57>

<item 58>
Verdun
Verdun was part of the middle kingdom of Lotharingia, and in 1374 it became a free imperial city of the Holy Roman Empire. The Bishopric of Verdun formed
together with Tull (Toul) and Metz the Three Bishoprics, which were annexed by France in 1552 (recognized in 1648 by the Peace of Westphalia).
</item 58>

<item 59>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 59>

<item 60>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 60>

<item 61>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 61>

<item 62>
Alfred Kurella
Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
</item 62>

<item 63>
Marcinkus
Marcinkus is a one-man play, by American author Tom Flannery based on the life of Roman Catholic Archbishop Paul Marcinkus.
</item 63>

<item 64>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 64>

<item 65>
Freystadt
Freystadt is a town in the district of Neumarkt in Bavaria, Germany. It is situated near the Rhine-Main-Danube Canal, 14 km southwest of Neumarkt in der
Oberpfalz, and 33 km southeast of Nuremberg.
</item 65>

<item 66>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 66>

<item 67>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 67>

<item 68>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 68>

<item 69>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 69>

<item 70>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 70>

<item 71>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 71>

<item 72>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 72>

<item 73>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 73>

<item 74>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 74>

<item 75>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 75>

<item 76>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 76>

<item 77>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 77>

<item 78>
Bernard of Saxe-Weimar
Bernard of Saxe-Weimar (; 16 August 160418 July 1639) was a German prince and general in the Thirty Years' War.
</item 78>

<item 79>
Wiehre
Wiehre (preceded in German with the definite article "die:" ""die Wiehre"") is a residential district at the edge of Freiburg im Breisgau, located southwards
and across the River Dreisam from the Old City. It is a desirable district, with comparatively quiet streets and many well-preserved commercial and residential
buildings dating from the 18th century and earlier. Housing there is expensive relative to the rest of the city. The Wiehre is bordered on the west by the
Rheintalbahn Karlsruhe-Basel, on the north by the Dreisam, on the east by the Waldsee (another district of Freiburg), and on the south by a wood known as the
Sternwald am Bromberg and the village of Günterstal (which also belongs to Freiburg). The Günterstal Landstrasse, which begins at the St. Martin's Gate in the
ancient town wall, bisects the Wiehre.
</item 79>

<item 80>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 80>

<item 81>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 81>

<item 82>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 82>

<item 83>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 83>

<item 84>
Spyrydon Lytvynovych
Spyrydon Lytvynovych was born on 6 December 1810 in Nadrichne, in Berezhany Raion, in Austrian Galicia (present-day Ukraine). He graduated of philosophy and
theology at the University of Lviv. He was ordained priest on 19 July 1835 and returned to Galicia where he served as preached and teacher of religion. In
February 1848 he was appointed as Greek Catholic pastor of the St. Barbara parish in Wien. Soon after he was appointed honorary Canon, and in 1852 he became the
first rector of the newly established Greek Catholic seminary.
</item 84>

<item 85>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 85>

<item 86>
Hans Bornemann
Hans Bornemann (active from 1448 - d. 1474) was a late Gothic painter who was active in Hamburg. The earliest written mention of him is a record that he
received an inheritance in 1448. He was one of the founders of the Guild of Saint Luke in Hamburg. He was active in the city council of Hamburg, and painted 17
portraits of princes for the Hamburg city hall. After his death his workshop was taken over by Hinrik Funhof, who in 1475 also married Bornemann's widow.
</item 86>

<item 87>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 87>

<item 88>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 88>

<item 89>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 89>

<item 90>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 90>

<item 91>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 91>

<item 92>
Hölderlinturm
The Hölderlinturm (English: Hölderlin Tower) is a building located in Tübingen, Germany that served as the place of residence and death in the final years of
poet Friedrich Hölderlin. He lived there from May 3, 1807 until his death in 1843. The building is located on the Neckar riverfront and is one of the most
popularly known sites in Tübingen.
</item 92>

<item 93>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 93>

<item 94>
Esztergom Basilica
The Primatial Basilica of the Blessed Virgin Mary Assumed Into Heaven and St Adalbert (), also known as the Esztergom Basilica (), is an ecclesiastic basilica
in Esztergom, Hungary, the mother church of the Archdiocese of Esztergom-Budapest, and the seat of the Catholic Church in Hungary. It is dedicated to the Saint
Mary of the Assumption and Saint Adalbert.
</item 94>

<item 95>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 95>

<item 96>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 96>

<item 97>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 97>

<item 98>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 98>

<item 99>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 99>

<item 100>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 100>
=== END ITEM id=441ec9b87b4cedae ===

=== ITEM id=b36471c6eae96542 ===
Gold sentences and facts:
Sentence 0: Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
  Fact 0.0: Till dom ensamma is a song written by Mauro Scocco.
  Fact 0.1: Till dom ensamma was recorded by Mauro Scocco himself on the 1991 album Dr. Space dagbok.
  Fact 0.2: Till dom ensamma was released as a single in 1991.
Sentence 1: Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
  Fact 1.0: Mauro Scocco was born on 11 September 1962.
  Fact 1.1: Mauro Scocco is a Swedish pop artist of Italian descent.
  Fact 1.2: Mauro Scocco has been described as 'one of the sharpest songwriters in Sweden'.
  Fact 1.3: Mauro Scocco was the singer for the pop group Ratata (1980–83).
  Fact 1.4: Ratata was transformed into a duo with Johan Ekelund (1983–89).
  Fact 1.5: Mauro Scocco has continued as a solo artist since Ratata.
  Fact 1.6: In 2014, Mauro Scocco cooperated with Plura Jonsson, releasing a joint album as 'Mauro & Plura'.

Retrieved items:
<item 1>
Du får göra som du vill
"Du får göra som du vill" is a song written by Patrik Isaksson and recorded by himself for his 1999 debut album "När verkligheten tränger sig på". The song was
awarded a Grammis award for "Song of the year 1999".
</item 1>

<item 2>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 2>

<item 3>
Gianluca Bollini
Gianluca Bollini is a Sammarinese footballer who plays for Sporting NovaValmarecchia and the San Marino national football team. He was born March 24, 1980.
</item 3>

<item 4>
Mauro Scocco
Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco
was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist
since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
</item 4>

<item 5>
Egidio Calloni
Egidio Calloni (born 1 December 1952 in Busto Arsizio, Province of Varese) is an Italian former football striker, best known for his stint at A.C. Milan.
</item 5>

<item 6>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 6>

<item 7>
Giovanni Sgro
Born in Seminara, Italy, Sgro emigrated to Australia in 1952. He was a painter and decorator. He was founding President of FILEF (Federation of Italian Migrant
</item 7>

<item 8>
Bondånger
Bondånger is a Swedish comedy TV series, originally airing over SVT 2 between 25 November 1997 – 8 December 1998. Appearing in the series were its creator Ronny
Eriksson and Anna-Lotta Larsson.
</item 8>

<item 9>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 9>

<item 10>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 10>
=== END ITEM id=b36471c6eae96542 ===
