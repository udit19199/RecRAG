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

=== ITEM id=23a58e5f73800424 ===
Gold sentences and facts:
Sentence 0: Portrait of a Lady, also known as La Schiavona (the woman from Dalmatia), is a 1510–12 portrait by Titian of an unknown woman.
  Fact 0.0: Portrait of a Lady is also known as La Schiavona.
  Fact 0.1: La Schiavona means the woman from Dalmatia.
  Fact 0.2: Portrait of a Lady is a 1510–12 portrait by Titian.
  Fact 0.3: Portrait of a Lady depicts an unknown woman.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.3: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence.
  Fact 1.4: The second version was commissioned in 1567.
  Fact 1.5: The second version was commissioned for the basilica at El Escorial.
Sentence 2: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 2.0: Pope Pius XII died on 9 October 1958.
  Fact 2.1: Roncalli watched the live funeral of Pope Pius XII.
  Fact 2.2: Roncalli watched the live funeral on 11 October, his last full day in Venice.
  Fact 2.3: Roncalli's journal was specifically concerned with the funeral.
  Fact 2.4: Roncalli's journal was specifically concerned with the abused state of the late pontiff's corpse.
  Fact 2.5: Roncalli left Venice for the conclave in Rome.
  Fact 2.6: Roncalli was well aware that he was papabile.
  Fact 2.7: Roncalli was elected after eleven ballots.
  Fact 2.8: Roncalli was elected to succeed the late Pius XII.
  Fact 2.9: Roncalli's election came as no surprise to him.
  Fact 2.10: Roncalli arrived at the Vatican with a return train ticket to Venice.

Retrieved items:
<item 1>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 1>

<item 2>
Jean Lambert-Rucki
Born in 1888 in Kraków, Poland, Jean Lambert-Rucki was the youngest of a large family. He was eleven years old when his father died suddenly. A child prodigy,
he earned a living by making portraits that surprised the Bourgeoisie of Kraków.
</item 2>

<item 3>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 3>

<item 4>
Archivio di Nuova Scrittura
The Archivio di Nuova Scrittura ("Archive of New Writing", "ANS") is a cultural association founded in 1988 in Milan, Italy by art collector Paolo Della Grazia.
The archive preserves a large artistic and documentary heritage about any form of artistic expression featuring the use of both the word and the sign. Born from
the encounter between Della Grazia and artist Ugo Carrega, in the 1990s the ANS became the main Italian research center on visual poetry, organizing
exhibitions, meetings and other cultural events. In 1998 the Archivio di Nuova Scrittura was deposited in part at the Mart in Rovereto (library, archives and
some artworks) and in part at the Museion in Bozen (artworks only). The artwork section of the ANS includes about 1,600 works by international artists at Mart
and about 2,000 at Museion. The ANS archives preserve, apart from the internal archive of the association (ANS fonds), the Fraccaro-Carrega fonds, containing
the papers of collector Marco Fraccaro and visual poet Ugo Carrega.
</item 4>

<item 5>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 5>

<item 6>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 6>

<item 7>
Raffaele di Paco
Raffaele di Paco (6 July 1908–21 May 1996) was an Italian road racing cyclist, who won five stages in the 1931 Tour de France four stages in the 1932 Tour de
France and two stages in the 1935 Tour de France, and wore the yellow jersey for a total of four days in 1931. One of these, after stage 5, he shared the lead
with Charles Pélissier. Di Paco was born and died in Fauglia, Tuscany.
</item 7>

<item 8>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 8>

<item 9>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 9>

<item 10>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 10>

<item 11>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 11>

<item 12>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 12>

<item 13>
Pope Paul VI
Paul VI supported the new-found harmony and cooperation with Protestants on so many levels. When Cardinal Augustin Bea went to see him for permission for a
joint Catholic-Protestant translation of the Bible with Protestant Bible societies, the pope walked towards him and exclaimed, "as far as the cooperation with
Bible societies is concerned, I am totally in favour." He issued a formal approval on Pentecost 1967, the feast on which the Holy Spirit descended on the
Christians, overcoming all linguistic difficulties, according to Christian tradition.
</item 13>

<item 14>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 14>

<item 15>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 15>

<item 16>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 16>

<item 17>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 17>

<item 18>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 18>

<item 19>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 19>

<item 20>
Lorenzo Costa the Younger
Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
</item 20>

<item 21>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 21>

<item 22>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 22>

<item 23>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 23>

<item 24>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 24>

<item 25>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 25>

<item 26>
Victor Razafimahatratra
Victor Razafimahatratra was born in Ambanitsilena-Ranomasina, and studied at the Major Seminary of Fianarantsoa before entering the Society of Jesus, more
commonly known as the Jesuits, on 19 September 1945. He continued his education at the Jesuit schools in Fianarantsoa, and then went to Belgium to study at the
Theological Faculty of Brussels and the Catechetical Center "Lumen Gentium", also in Brussels.
</item 26>

<item 27>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 27>

<item 28>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 28>

<item 29>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 29>

<item 30>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 30>

<item 31>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 31>

<item 32>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 32>

<item 33>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 33>

<item 34>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 34>

<item 35>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 35>

<item 36>
Innocenzo Ferrieri
Innocenzo Ferrieri (1810–1887) was an Italian cardinal of the Roman Catholic Church. Ferrieri was appointed Titular Archbishop of Side on 4 October 1847. He was
elevated to Cardinal on 13 March 1868 by Pope Pius IX and appointed Cardinal-Priest of the Cardinal Titular Church of Santa Cecilia on 24 September 1868.
</item 36>

<item 37>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 37>

<item 38>
Louis J. Gallagher
Born in Boston, Louis J. Gallagher entered the Society of Jesus on August 15, 1905, and was ordained as a priest in 1920, and worked for a while as the
headmaster of Xavier High School in New York City (1921–22).
</item 38>

<item 39>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 39>

<item 40>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 40>

<item 41>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 41>

<item 42>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 42>

<item 43>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 43>

<item 44>
Giovanni Sgro
Born in Seminara, Italy, Sgro emigrated to Australia in 1952. He was a painter and decorator. He was founding President of FILEF (Federation of Italian Migrant
</item 44>

<item 45>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 45>

<item 46>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 46>

<item 47>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 47>

<item 48>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 48>

<item 49>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 49>

<item 50>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 50>

<item 51>
Antonio Tosti
Antonio Tosti (4 October 1776 – 20 March 1866) was Catholic Cardinal-Priest of San Pietro in Montorio in Rome and later Camerlengo of the Sacred College of
Cardinals and Librarian of the Vatican Library.
</item 51>

<item 52>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 52>

<item 53>
Victor Razafimahatratra
Victor Razafimahatratra, SJ (8 September 1921 – 6 October 1993) was a Malagasy Cardinal of the Roman Catholic Church. He served as Archbishop of Antananarivo
from 1976 until his death, and was elevated to the cardinalate in 1976.
</item 53>

<item 54>
Mantua Cathedral
Mantua Cathedral () in Mantua, Lombardy, northern Italy, is a Roman Catholic cathedral dedicated to Saint Peter. It is the seat of the Bishop of Mantua.
</item 54>

<item 55>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 55>

<item 56>
Cesare Procaccini
Procaccini was a member of the Communist Refoundation Party of Fausto Bertinotti since 1998, but in 2010 he passed to the Party of Italian Communists and after
only three years he was appointed General Secretary of the party, taking the place of PdCI's historical leader Oliviero Diliberto.
</item 56>

<item 57>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 57>

<item 58>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 58>

<item 59>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 59>

<item 60>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 60>

<item 61>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 61>

<item 62>
Marvin Felix Camillo
Marvin Felix Camillo (born 1937, Newark, New Jersey – January 22, 1988, La Rochelle, France) was an American theater director and actor, noted for his founding
of The Family theater company, a group in New York largely made up of ex-convicts.
</item 62>

<item 63>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 63>

<item 64>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 64>

<item 65>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 65>

<item 66>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 66>

<item 67>
Vatican City
The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from
Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in
the general area the Romans called vaticanus ager,`` Vatican territory''.
</item 67>

<item 68>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 68>

<item 69>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 69>

<item 70>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 70>

<item 71>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 71>

<item 72>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 72>

<item 73>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 73>

<item 74>
Egidio Calloni
Egidio Calloni (born 1 December 1952 in Busto Arsizio, Province of Varese) is an Italian former football striker, best known for his stint at A.C. Milan.
</item 74>

<item 75>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 75>

<item 76>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 76>

<item 77>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 77>

<item 78>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 78>

<item 79>
Quadragesimo anno
Quadragesimo anno (Latin for "In the 40th Year") is an encyclical issued by Pope Pius XI on 15 May 1931, 40 years after Leo XIII's encyclical "Rerum novarum,"
further developing Catholic social teaching. Unlike Leo XIII, who addressed the condition of workers, Pius XI discusses the ethical implications of the social
and economic order. He describes the major dangers for human freedom and dignity arising from unrestrained capitalism, socialism, and totalitarian communism. He
also calls for the reconstruction of the social order based on the principles of solidarity and subsidiarity.
</item 79>

<item 80>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 80>

<item 81>
Arto Monaco
Arto Monaco was born November 15, 1913 in Elizabethtown, New York. He died November 21, 2003 in Upper Jay, New York. He was an artist, theme park designer, toy
designer, and cartoonist. Arto is buried in Mountain View Cemetery located in Upper Jay. His mother was Ida Martin. He is the son of Louis B. Monaco, an Italian
immigrant; Italian restaurant owner and entrepreneur. In 1941, he married Glad Burrell of Au Sable Forks, New York.
</item 81>

<item 82>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 82>

<item 83>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 83>

<item 84>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 84>

<item 85>
Stefan Lehner
From 1978–2004 he lived and worked in Fribourg (Switzerland), and also studied Philosophy, Mathematics, Language and Communication Coach in Enterprises, and was
member of the Committee of the Art Laboratory Belluard Bollwerk International.
</item 85>

<item 86>
Forlanini (district of Milan)
Forlanini is a district ("quartiere") of Milan, Italy. It is part of the Zone 4 administrative division, located east of the city centre.
</item 86>

<item 87>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 87>

<item 88>
Walter Schneiter
Walter Schneiter (2 July 1923 – 2 September 1972) was a Swiss football forward who played for Switzerland in the 1950 FIFA World Cup. He also played for FC
Zürich.
</item 88>

<item 89>
Paolo Del Bianco
Born in Florence, Italy, Paolo Del Bianco graduated at the University of Florence in 1972 with a degree in architecture. In the period 1972–1975 he was
assistant professor at the Faculty of Architecture at the University of Florence. He then focused on building construction for the hotel industry. He designed
and built hotels and a conference center in Florence, later overseeing their management.
</item 89>

<item 90>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 90>

<item 91>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 91>

<item 92>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 92>

<item 93>
Prospero Gallinari
Prospero Gallinari (1 January 1951 – 14 January 2013), also known as "Gallo" (i.e. "rooster"), was an Italian terrorist, a member of the Red Brigades (BR) in
the 1970s and 1980s.
</item 93>

<item 94>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 94>

<item 95>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 95>

<item 96>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 96>

<item 97>
Laurean Rugambwa
Laurean Rugambwa (July 12, 1912 – December 8, 1997) was the first modern native African Cardinal of the Roman Catholic Church. He served as Archbishop of Dar es
Salaam from 1968 to 1992, and was elevated to the cardinalate in 1960.
</item 97>

<item 98>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 98>

<item 99>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 99>

<item 100>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 100>
=== END ITEM id=23a58e5f73800424 ===

=== ITEM id=b713826d54d51b65 ===
Gold sentences and facts:
Sentence 0: Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video. It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne / Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul, and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
  Fact 0.0: Batman: Under the Red Hood is a 2010 American animated superhero direct-to-video film.
  Fact 0.1: Batman: Under the Red Hood was produced by Warner Bros. Animation.
  Fact 0.2: Batman: Under the Red Hood was released by Warner Home Video.
  Fact 0.3: Batman: Under the Red Hood is the eighth feature in the DC Universe Animated Original Movies series.
  Fact 0.4: Batman: Under the Red Hood was released on July 27, 2010.
  Fact 0.5: Bruce Greenwood stars as Bruce Wayne / Batman in Batman: Under the Red Hood.
  Fact 0.6: Jensen Ackles stars as the Red Hood / Jason Todd in Batman: Under the Red Hood.
  Fact 0.7: John DiMaggio stars as the Joker in Batman: Under the Red Hood.
  Fact 0.8: Neil Patrick Harris stars as Nightwing / Dick Grayson in Batman: Under the Red Hood.
  Fact 0.9: Jason Isaacs stars as Ra's al Ghul in Batman: Under the Red Hood.
  Fact 0.10: Wade Williams stars as Black Mask in Batman: Under the Red Hood.
  Fact 0.11: The screenplay of Batman: Under the Red Hood was written by Judd Winick.
  Fact 0.12: Judd Winick also wrote the 'Under the Hood' run in the monthly Batman comic.
Sentence 1: "Nothing Suits Me Like a Suit" is a song performed by Neil Patrick Harris and the cast of the comedy series "How I Met Your Mother" from the 100th episode "Girls Versus Suits". Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing the song.
  Fact 1.0: 'Nothing Suits Me Like a Suit' is a song performed by Neil Patrick Harris and the cast of the comedy series How I Met Your Mother.
  Fact 1.1: 'Nothing Suits Me Like a Suit' is from the 100th episode of How I Met Your Mother, 'Girls Versus Suits'.
  Fact 1.2: Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing 'Nothing Suits Me Like a Suit'.

Retrieved items:
<item 1>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 1>

<item 2>
Batman: Under the Red Hood
Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video.
It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne /
Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul,
and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
</item 2>

<item 3>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 3>

<item 4>
Batman: Arkham City
At a press conference held by Bruce Wayne to declare his opposition to Arkham City, TYGER mercenaries arrest and imprison him in Arkham City. Hugo Strange
discloses his knowledge of Wayne's dual identity as Batman before releasing him into the prison's criminal populace. While Strange prepares to commence
"Protocol 10", Wayne obtains his equipment via airdrop from Alfred Pennyworth, allowing him to become Batman. He first saves Catwoman from being executed by
Two-Face, who hopes to gain respect by murdering her. After Joker attempts to assassinate Catwoman, Batman tracks him to his hideout in the Sionis Steelmill,
believing Joker may know the truth behind Protocol 10.There, Batman learns that the unstable properties of the Titan formula are mutating in Joker's blood,
gradually killing him. Joker captures Batman and performs a blood transfusion on him, infecting him with the same fatal disease. Joker also reveals that Gotham
hospitals have been poisoned with his infected blood. Desperate to save himself and innocent citizens, Batman seeks out Mr. Freeze, who had been developing a
cure but has since been kidnapped by the Penguin.
</item 4>

<item 5>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 5>

<item 6>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 6>

<item 7>
Nothing Suits Me Like a Suit
"Nothing Suits Me Like a Suit" is a song performed by Neil Patrick Harris and the cast of the comedy series "How I Met Your Mother" from the 100th episode
"Girls Versus Suits". Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing the song.
</item 7>

<item 8>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 8>

<item 9>
Batman (Terry McGinnis)
However, as the Justice League Unlimited episode ``Epilogue ''reveals, Terry ultimately grows into full acceptance of his role as Batman, and somewhere along
the line discloses his secret to Dana. Despite knowing his secret, Dana shows to have accepted his double life and is willing to be with him, even if her safety
is threatened. She is also frustrated with the fact that they have been dating for years and have not married. Although it takes him some time to get over his
fears for her safety in the event that his identity is ever compromised, the episode ends with Terry planning to propose to her.
</item 9>

<item 10>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 10>
=== END ITEM id=b713826d54d51b65 ===
