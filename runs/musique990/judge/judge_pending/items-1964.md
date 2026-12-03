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

This file has 4 items.

=== ITEM id=d813dab8e34098c4 ===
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
Candidacy
Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained
(hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being
recognized as worthy of being ordained just before their ordination as permanent deacons.
</item 1>

<item 2>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 2>

<item 3>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 3>

<item 4>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 4>

<item 5>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 5>

<item 6>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 6>

<item 7>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 7>

<item 8>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 8>

<item 9>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 9>

<item 10>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 10>

<item 11>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 11>

<item 12>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 12>

<item 13>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 13>

<item 14>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 14>

<item 15>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 15>

<item 16>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 16>

<item 17>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 17>

<item 18>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 18>

<item 19>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 19>

<item 20>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 20>
=== END ITEM id=d813dab8e34098c4 ===

=== ITEM id=da0f0d02d58a967d ===
Gold sentences and facts:
Sentence 0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 0.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 0.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 0.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
Sentence 1: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment. Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the first one in the franchise to be computer-animated.
  Fact 1.0: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film.
  Fact 1.1: Care Bears: Journey to Joke-a-lot was produced by Nelvana Limited.
  Fact 1.2: Care Bears: Journey to Joke-a-lot was released by Lions Gate Home Entertainment.
  Fact 1.3: Care Bears: Journey to Joke-a-lot was directed by Mike Fallows.
  Fact 1.4: Care Bears: Journey to Joke-a-lot was written by Jeffrey Alan Schecter.
  Fact 1.5: Care Bears: Journey to Joke-a-lot was the fourth film to star the Care Bears.
  Fact 1.6: Care Bears: Journey to Joke-a-lot was the first Care Bears film in 17 years.
  Fact 1.7: Care Bears: Journey to Joke-a-lot was the first film in the Care Bears franchise to be computer-animated.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma is also known by the Spanish name meaning 'Hill House'.
  Fact 2.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.2: Casa Loma is now a historic house museum and landmark.
  Fact 2.3: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 2.4: The architect of Casa Loma was E. J. Lennox.
  Fact 2.5: E. J. Lennox designed several other city landmarks.
  Fact 2.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 1>

<item 2>
Allandale (Toronto)
Allandale is a historic house in Toronto, Ontario, Canada. It was built by prominent brewer Enoch Turner in 1856 on Sherbourne Street just north of Dundas St..
When it was built this was the fringe of the town, and the house is rural in appearance with a style common to rural Ontario in this period. The house was named
after William Allan, who had owned the large Moss Park estate upon which the house was built.
</item 2>

<item 3>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 3>

<item 4>
Care Bears: Journey to Joke-a-lot
Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment.
Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the
first one in the franchise to be computer-animated.
</item 4>

<item 5>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 5>

<item 6>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 6>

<item 7>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 7>

<item 8>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 8>

<item 9>
Build-A-Bear Workshop
Build - A-Bear Workshop was founded by Maxine Clark in 1997, with its first store in the Saint Louis Galleria. By 2010, the store had sold over 50 million bears
and had over 400 stores in operation worldwide in Australia, Bahrain, Canada, Denmark, Germany, Ireland, Japan, Kuwait, Mexico, Norway, Qatar, Singapore, South
Africa, Sweden, Thailand, Turkey, the United Arab Emirates, and the United Kingdom. The chain also originally had at least one store in Brazil and one in Oman,
but both have since closed for reasons undisclosed.
</item 9>

<item 10>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 10>
=== END ITEM id=da0f0d02d58a967d ===

=== ITEM id=05cb9b92ffb39be9 ===
Gold sentences and facts:
Sentence 0: The Tucson Amigos were a soccer club based in Tucson, Arizona that competed in the SISL, USISL and United Soccer Leagues. Founder of the Tucson Amigos was Dennis Archer a local business owner of the Tucson Amigos Indoor Soccer Center.
  Fact 0.0: The Tucson Amigos were a soccer club based in Tucson, Arizona.
  Fact 0.1: The Tucson Amigos competed in the SISL.
  Fact 0.2: The Tucson Amigos competed in the USISL.
  Fact 0.3: The Tucson Amigos competed in the United Soccer Leagues.
  Fact 0.4: Dennis Archer was the founder of the Tucson Amigos.
  Fact 0.5: Dennis Archer was a local business owner of the Tucson Amigos Indoor Soccer Center.
Sentence 1: In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991 National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
  Fact 1.0: In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League season.
  Fact 1.1: Miranda earned Rookie of the Year honors with the Amigos.
  Fact 1.2: Miranda graduated from Sunnyside High School.
  Fact 1.3: In 1990, Miranda entered Yavapai College.
  Fact 1.4: Miranda was a member of the 1990 National Junior College Champions men's soccer team at Yavapai College.
  Fact 1.5: Miranda was a member of the 1991 National Junior College Runner-Up men's soccer team at Yavapai College.
  Fact 1.6: Miranda transferred to Sangamon State for the 1992 and 1993 seasons.
  Fact 1.7: In 1993, Sangamon State won the NAIA national men's soccer championship.
  Fact 1.8: In 1996, Miranda played for the New Mexico Chiles in the USISL Select League.
  Fact 1.9: In 1997, Miranda moved to the Arizona Sahuaros of the USISL D-3 Pro League.
  Fact 1.10: Miranda broke his leg during the 1997 season.
  Fact 1.11: Miranda's broken leg led to his taking the boys' head coaching position at Sunnyside High School.
  Fact 1.12: Miranda returned to playing in 2000 with the Tucson Fireballs.
  Fact 1.13: In 2009, Miranda became an assistant coach of the women's team at Pima Community College.

Retrieved items:
<item 1>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 1>

<item 2>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 2>

<item 3>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 3>

<item 4>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 4>

<item 5>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 5>

<item 6>
Khasim Mirza
Born to an Indian father and a Filipina mother, Mirza played for the University of Santo Tomas Growling Tigers in the University Athletic Association of the
Philippines for three seasons (2007 to 2009). He then played for the Philippine Patriots in the Asean Basketball League from 2009 to 2010 before being drafted
16th overall in the second round of the 2010 PBA draft by PBA expansion team Meralco Bolts.
</item 6>

<item 7>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 7>

<item 8>
Robson Moura
Moura is known for his innovative style and ever-evolving technique in the world of jiu-jitsu. He won his division in the BJJ Mundials from 1996 through 2000,
and again in 2007. He is recognized by the IBJJF, CBJJF & CBJJO. Having established and taught at academies in Brazil, he runs his Robson Moura Brazilian Jiu
Jitsu Academy at 11220 W. Hillsborough, Tampa, Florida.
</item 8>

<item 9>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 9>

<item 10>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 10>
=== END ITEM id=05cb9b92ffb39be9 ===

=== ITEM id=215cc9ad50d77a93 ===
Gold sentences and facts:
Sentence 0: The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration. For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the obligation to prohibit these trades.
  Fact 0.0: The U.S. Senate passed a reform bill in May 2010.
  Fact 0.1: The U.S. House passed a reform bill in December 2009.
  Fact 0.2: These two bills must now be reconciled.
  Fact 0.3: The New York Times provided a comparative summary of the features of the two bills.
  Fact 0.4: The two bills address the principles enumerated by the Obama administration to varying extents.
  Fact 0.5: The Volcker Rule against proprietary trading is not part of the legislation.
  Fact 0.6: In the Senate bill, regulators have the discretion but not the obligation to prohibit proprietary trades.
Sentence 1: Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy. This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as well as the second consecutive midterm election where party control of the said chamber changed hands. Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future Louisiana Attorney General Jeff Landry.
  Fact 1.0: Republicans regained control of the chamber they had lost in the 2006 midterm elections.
  Fact 1.1: Republicans picked up a net total of 63 seats.
  Fact 1.2: The gains erased the gains Democrats made in 2006 and 2008.
  Fact 1.3: The sitting U.S. President's party usually loses seats in a midterm election.
  Fact 1.4: The 2010 election resulted in the highest loss of a party in a House midterm election since 1938.
  Fact 1.5: The 2010 election resulted in the largest House swing since 1948.
  Fact 1.6: The 2010 election was the Republicans' largest gain in House seats since 1938.
  Fact 1.7: Republicans gained the most in New York state, where they picked up six seats.
  Fact 1.8: Republicans defeated five incumbents in New York state.
  Fact 1.9: Republicans won an open Democratic district in New York state.
  Fact 1.10: The heavy Democratic Party losses were attributed to anger with President Obama.
  Fact 1.11: The heavy Democratic Party losses were attributed to opposition to the Affordable Care Act.
  Fact 1.12: The heavy Democratic Party losses were attributed to large budget deficits.
  Fact 1.13: The heavy Democratic Party losses were attributed to the weak economy.
  Fact 1.14: The 2010 election was the third consecutive midterm election in a president's first term where the Republican Party made gains in the House of Representatives.
  Fact 1.15: The 2010 election was the second consecutive midterm election where party control of the said chamber changed hands.
  Fact 1.16: Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott.
  Fact 1.17: Notable freshmen included future Governor of Delaware John Carney.
  Fact 1.18: Notable freshmen included future Director of the Office of Management and Budget Mick Mulvaney.
  Fact 1.19: Notable freshmen included future Secretary of State Mike Pompeo.
  Fact 1.20: Notable freshmen included future Lieutenant Governor of Arkansas Tim Griffin.
  Fact 1.21: Notable freshmen included future Louisiana Attorney General Jeff Landry.
Sentence 2: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
  Fact 2.0: The Senate is currently composed of 51 Republicans.
  Fact 2.1: The Senate is currently composed of 47 Democrats.
  Fact 2.2: The Senate is currently composed of 2 independents.
  Fact 2.3: Both independents in the Senate caucus with the Democrats.

Retrieved items:
<item 1>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 1>

<item 2>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 2>

<item 3>
Affordable Health Care for America Act
The Affordable Health Care for America Act (or HR 3962) was a bill that was crafted by the United States House of Representatives in October 29th of 2009. It
never became law as originally drafted. At the encouragement of the Obama administration, the 111th Congress devoted much of its time to enacting reform of the
United States' health care system. Known as the ``House bill '', HR 3962 was the House of Representatives' chief legislative proposal during the health reform
debate.
</item 3>

<item 4>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 4>

<item 5>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 5>

<item 6>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 7>

<item 8>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 8>

<item 9>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 9>

<item 10>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 10>
=== END ITEM id=215cc9ad50d77a93 ===
