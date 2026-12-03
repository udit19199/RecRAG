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

=== ITEM id=24d4f5da8dfc29af ===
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
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 1>

<item 2>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 2>

<item 3>
Lee Eddy
Lee Eddy is an American stage actress, comedian and writer. She was born in Shreveport, Louisiana where as a child she was a member of The Peter Pan Players.
Eddy has appeared in the one-woman show "LadeeLeroy". Eddy regularly performs in Austin, Texas with the Salvage Vanguard Theater. She was well-reviewed when she
appeared in an annual production of "The Santaland Diaries".
</item 3>

<item 4>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 4>

<item 5>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 5>

<item 6>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 6>

<item 7>
Ton Masseurs
Ton Masseurs (born 7 December 1947, in Kaatsheuvel, the Netherlands) is a Dutch guitarist noted as one of the first pedal steel guitar players in Europe. He was
the lead guitar/steel guitar player, and a founding member, of the Dutch Country and Western band The Tumbleweeds, who had a number one hit with their version
of the Merle Haggard song "Somewhere Between" (1975). Masseurs was the band's musical leader and producer.
</item 7>

<item 8>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 8>

<item 9>
Lisa Tetzner
Lisa Tetzner (born in Zittau, Saxony on 10 November 1894; died on 2 July 1963 in Carona, Switzerland) was a German-born Swiss children's book writer known for
her work with fairy-tales. In 1924 she married Kurt Held, a Jewish Communist.
</item 9>

<item 10>
Ann Jäderlund
Ann Jäderlund (born 1955) is a Swedish poet and playwright. She made her literary debut in 1985 with the poetry collection "Vimpelstaden". Other collections are
"Snart går jag i sommaren ut" from 1990 and "I en cylinder i vattnet av vattengråt" from 2006. She was awarded the Dobloug Prize in 2004.
</item 10>

<item 11>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 11>

<item 12>
Del LaGrace Volcano
Del LaGrace Volcano (born July 26th, 1957) is a genderqueer artist, performer, and activist from California. A formally trained photographer, Del's work
includes installation, performance and film and interrogates the performance of gender on several levels, especially the performance of masculinity and
femininity.
</item 12>

<item 13>
Emmett Williams
Emmett Williams (4 April 1925 – 14 February 2007) was an American poet and visual artist. He was married to British visual artist Ann Nöel.
</item 13>

<item 14>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 14>

<item 15>
Maya Pedersen-Bieri
Maya Pedersen-Bieri (born 27 November 1972 in Spiez) is a Swiss-Norwegian skeleton racer who has competed since 1995. She won the gold medal in the women's
skeleton event at the 2006 Winter Olympics in Turin. She retired from the sport in 2010 before returning to compete for Norway (the country of her husband and
coach, Snorre Pedersen) in 2016, becoming at the oldest woman to start a World Cup race when she returned to the top level of skeleton in 2017. She is listed in
the International Bobsleigh and Skeleton Federation athlete registration system as Maya Pedersen.
</item 15>

<item 16>
Tsilla Chelton
Tsilla Chelton (21 June 1919 – 15 July 2012) was a French actress of theatre and film, famous for playing the main role in 1990 film Tatie Danielle, in which
she was nominated for a Cesar award and as an elderly Dominican in Soeur Sourire.
</item 16>

<item 17>
Infruset
On October 28, 2012, the first public performance of "Infruset" was celebrated as cinema event with broadcasts in cinemas and theaters in Sweden, Germany and
Switzerland. The premiere consisted of two parts – a biography of Gustaf Fröding and interviews with band members, and the live performance of the new songs.
</item 17>

<item 18>
Petter Næss
Petter Næss (born 14 March 1960 in Oslo, Norway) is a Norwegian actor and film director. His first film as a director was the comedy "Absolutt blåmandag" in
1999. Næss is best known for his work directing two of the three films about Ingvar Ambjørnsen's Elling character, "Elling" (2000), which was nominated for the
foreign language film Oscar and "Elsk meg i morgen" (Love Me Tomorrow), (2005), in addition to "Bare Bea" (2003), "Mozart and the Whale" (2005) and "Hoppet"
("The Jump", 2007) in Sweden. In 2008 Næss portrayed the war hero Martin Linge in the movie "Max Manus".
</item 18>

<item 19>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 19>

<item 20>
1971 Swedish Open
The 1971 Swedish Open was a combined men's and women's tennis tournament played on outdoor clay courts held in Båstad, Sweden. The event was classified as a
Group C category tournament and was part of the 1971 Grand Prix circuit. It was the 24th edition of the tournament and was held from 5 July through 11 July
1971. Ilie Năstase and Helga Masthoff won the singles titles.
</item 20>

<item 21>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 21>

<item 22>
Feist (singer)
Leslie Feist (born 13 February 1976), known professionally as Feist, is a Canadian indie pop singer - songwriter and guitarist, performing both as a solo artist
and as a member of the indie rock group Broken Social Scene.
</item 22>

<item 23>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 23>

<item 24>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 24>

<item 25>
Hermine Kittel
Hermine Kittel (December 2, 1879 – April 7, 1948) was an Austrian contralto from Vienna. She studied singing with Amalie Materna in Vienna. She made her
operatic debut in 1897 in Ljubljana. Kittle first sang under Gustav Mahler at the Vienna Hofoper (Vienna State Opera) and later premiered in a revision of
"Ariadne auf Naxos". She sang at the Bayreuth Festival in 1902 and 1908, where she sang Erda in "Der Ring des Nibelungen". She also sang at the Salzburg
Festival, where she often played Marcellina in "The Marriage of Figaro".
</item 25>

<item 26>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 26>

<item 27>
Jag tror på sommaren
Jag tror på sommaren is a summertime song written by Stig Olin, and recorded by Mats Olin and released as a single in 1967. The Mats Olin recording beame a
Svensktoppen hit for 12 weeks between 21 May-6 August 1967.
</item 27>

<item 28>
Oldest people
Rank Name Sex Birth date Death date Age Place of death or residence Jeanne Calment 21 February 1875 4 August 1997 122 years, 164 days France Sarah Knauss 24
September 1880 30 December 1999 119 years, 97 days United States Lucy Hannah 16 July 1875 21 March 1993 117 years, 248 days United States Marie - Louise
Meilleur 29 August 1880 16 April 1998 117 years, 230 days Canada 5 Violet Brown 10 March 1900 15 September 2017 117 years, 189 days Jamaica 6 Emma Morano 29
November 1899 15 April 2017 117 years, 137 days Italy 7 Nabi Tajima 4 August 1900 Living 7004428270000000000 ♠ 117 years, 93 days Japan 8 Misao Okawa 5 March
1898 1 April 2015 117 years, 27 days Japan 9 María Capovilla 14 September 1889 27 August 2006 116 years,
</item 28>

<item 29>
Natalie Horler
Natalie Horler was born in Bonn, North Rhine-Westphalia, Germany to British parents who had moved to Germany in 1980. Her father, David Horler, is a jazz
musician and her mother, Christine, is a foreign languages teacher. Horler grew up with her 2 siblings. Natalie soon began singing jazz songs in her father's
studio as well as songs from Disney movies.
</item 29>

<item 30>
Bondånger
Bondånger is a Swedish comedy TV series, originally airing over SVT 2 between 25 November 1997 – 8 December 1998. Appearing in the series were its creator Ronny
Eriksson and Anna-Lotta Larsson.
</item 30>

<item 31>
Hagar Olsson
Alli Hagar Olsson (born 16 September 1893 in Kustavi, dead 21 February 1978 in Helsinki) was a Swedish-speaking Finnish writer, literary critic, playwright and
translator.
</item 31>

<item 32>
Tittsworth
Jesse Tittsworth (born 26 February 1979), better known under his stage name Tittsworth, is an American DJ, producer, night club owner, and record label owner.
He has worked with the likes of Q-Tip, Theophilus London, Pitbull, Kid Sister and more. He has been featured on MTV, VIBE, Pitchfork, XLR8R, and countless other
outlets.
</item 32>

<item 33>
Gisela Litz
Gisela Litz (born December 14, 1922) is a German contralto. She sang frequently at the Bayreuth Festival. A recording is available of her singing as one of the
Rhinemaidens in "Der Ring des Nibelungen" conducted by Clemens Krauss in 1953.
</item 33>

<item 34>
Marina Pettersson-Engström
Marina Pettersson-Engström (born 21 September 1987) is a Swedish footballer. She played as a centre back for Damallsvenskan club KIF Örebro DFF and the Sweden
women's national football team. After eleven seasons playing for KIF Örebro, she retired shortly after the conclusion of the 2015 season. Following the birth of
her child she agreed a return to Örebro ahead of the 2017 season.
</item 34>

<item 35>
Annette Richardson Dinwoodey
Annette Richardson Dinwoodey (February 17, 1906 – January 21, 2007) was an American radio singer and centenarian. She sang with the Mormon Tabernacle Choir from
1971 to 1973. She was a contralto.
</item 35>

<item 36>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 36>

<item 37>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 37>

<item 38>
Du får göra som du vill
"Du får göra som du vill" is a song written by Patrik Isaksson and recorded by himself for his 1999 debut album "När verkligheten tränger sig på". The song was
awarded a Grammis award for "Song of the year 1999".
</item 38>

<item 39>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 39>

<item 40>
Mandel Karlsson
Mandel Karlsson, also known as 91:an Karlsson or simply 91:an, is a Swedish comic book character and the main protagonist in the comic strip series "" (Eng: "№
91"). He was created in 1932 by Rudolf Petersson. The series is now published in its own bi-weekly comic book, "", and also as a single strip in the popular
weekly women's magazine "Året Runt".
</item 40>

<item 41>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 41>

<item 42>
List of oldest surviving professional wrestlers
6 Mitsuo Momota 7004252230000000000 ♠ 69 years, 21 days September 21, 1948 Most recent match took place at the Wrestle - 1 card on May 14, 2017, in Japan. 7
Yoshiaki Fujiwara 7004250050000000000 ♠ 68 years, 168 days April 27, 1949 Makes occasional appearances in Japan as of 2017. 8 Kevin Sullivan 7004248230000000000
♠ 67 years, 351 days October 26, 1949 Most recent match took place on June 9, 2017 at H2O Wrestling in Williamstown, New Jersey. 9 Jerry Lawler
7004247890000000000 ♠ 67 years, 317 days November 29, 1949 Wrestles in independent shows and is currently a color commentator for WWE. 10 Gran Hamada
7004244260000000000 ♠ 66 years, 319 days November 27, 1950 Makes occasional appearances in Japan as of 2017.
</item 42>

<item 43>
Catharina Wallenstedt
Catharina Wallenstedt was the daughter of Bishop Laurentius Olai Wallius and Catharina Tidemansdotter, and was alongside her siblings ennobled in 1650. She was
maid of honour to Queen Christina of Sweden in 1649–1655. In 1655 she married Edvard Ehrenstéen (died 1686). She was the mother-in-law to Nils Gyldenstolpe and
Arvid Horn.
</item 43>

<item 44>
Paul Bühlmann
Paul Bühlmann (12 February 1927 – 15 July 2000) was a Swiss comedian, radio personality, and stage and film actor starring usually in Swiss German language
cinema and television and stage productions.
</item 44>

<item 45>
Gustaf Skarsgård
Gustaf Skarsgård was born in Stockholm, Sweden, to Swedish actor Stellan Skarsgård and his first wife, My, a physician. He has five siblings: Alexander, Sam,
Bill, Eija and Valter, and two half-brothers Ossian and Kolbjörn from his father's second wife, Megan Everett. Alexander, Bill, and Valter are also actors. His
godfather is Swedish actor Peter Stormare.
</item 45>

<item 46>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 46>

<item 47>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 47>

<item 48>
Melissa Reeves
Melissa Reeves Reeves (left) with Ty Treadway in 2010 Melissa Brennan (1967 - 03 - 14) March 14, 1967 (age 50) Eatontown, New Jersey, U.S. Other names Melissa
Brennan Missy Brennan Melissa B. Reeves Melissa Brennan Reeves Missy Reeves Occupation Actress Years active 1983 -- present Spouse (s) Scott Reeves (m. 1990)
Children
</item 48>

<item 49>
Hans Mathisen
Hans Mathisen (born 27 July 1967 in Sandefjord, Norway) is a Norwegian Jazz guitarist, educated on the Jazzprogram at Trondheim musikkonservatorium (1988–90),
well known for his Pat Metheny and Wes Montgomery inspired performances. He is the brother of Jazz musicians Per Mathisen (bass), Nils Mathisen (keyboards,
guitar and violon) and Ole Mathisen (saxophone and clarinet).
</item 49>

<item 50>
List of oldest surviving professional wrestlers
Rank Name Sex Age Birth Notes Dory Funk Jr. 7004280100000000000 ♠ 76 years, 251 days February 3, 1941 Still wrestles in his own promotion Funking Conservatory
and various independent promotions in Japan. Great Kojika 7004275610000000000 ♠ 75 years, 167 days April 28, 1942 Still wrestles for Big Japan Pro Wrestling.
Bushwhacker Luke 7004258450000000000 ♠ 70 years, 277 days January 8, 1947 Wrestles independent shows as of 2017 Nikolai Volkoff 7004255660000000000 ♠ 69 years,
363 days October 14, 1947 Wrestled independent shows in the US and Canada as of June 2017. 5 Great Kabuki 7004252360000000000 ♠ 69 years, 34 days September 8,
1948 Most recent match took place on May 21, 2017, in Japan for All Japan Pro Wrestling.
</item 50>
=== END ITEM id=24d4f5da8dfc29af ===

=== ITEM id=61d30b4cb8b0b832 ===
Gold sentences and facts:
Sentence 0: Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St. Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh Steelers, Dallas Cowboys and Cincinnati Bengals.
  Fact 0.0: Erik Jensen was born on October 11, 1980, in Appleton, Wisconsin.
  Fact 0.1: Erik Jensen is a former American football tight end of the National Football League.
  Fact 0.2: Erik Jensen was drafted by the St. Louis Rams in the seventh round of the 2004 NFL Draft.
  Fact 0.3: Erik Jensen played college football at Iowa.
  Fact 0.4: Erik Jensen was a member of the San Francisco 49ers.
  Fact 0.5: Erik Jensen was a member of the Pittsburgh Steelers.
  Fact 0.6: Erik Jensen was a member of the Dallas Cowboys.
  Fact 0.7: Erik Jensen was a member of the Cincinnati Bengals.
Sentence 1: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 1.0: John C. Petersen was born on November 2, 1842, and died on July 10, 1887.
  Fact 1.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 1.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 1.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 1.4: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 1.5: John C. Petersen was opposed for re-election by a Democrat.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 2.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.2: Pulaski High School serves students in grades 9 through 12.
  Fact 2.3: The mascot of Pulaski High School is the Red Raider.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 1>

<item 2>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 2>

<item 3>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 3>

<item 4>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 4>

<item 5>
Reese Court
Reese Court is a 6,000-seat multi-purpose arena in Cheney, Washington, on the campus of Eastern Washington University. It is home to the EWU Eagles basketball
team and replaced Eastern Washington Fieldhouse in 1975. It was the host venue of the 2004 Big Sky Conference men's basketball tournament, and is located
southwest of the football stadium, Roos Field.
</item 5>

<item 6>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 6>

<item 7>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 7>

<item 8>
Jolly Jack Creek
Jolly Jack Creek is a creek located in British Columbia. The creek flows south into Boundary Creek. This creek was named after local prospector Jolly Jack
Thornton who was the second white settler in the district. This creek is also called "Jolly Creek".
</item 8>

<item 9>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 9>

<item 10>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 10>

<item 11>
List of counties in Maine
This is a list of the sixteen counties in the U.S. state of Maine. Before statehood, Maine was officially part of the state of Massachusetts and was called the
District of Maine. Maine was granted statehood on March 15, 1820 as part of the Missouri Compromise. Nine of the sixteen counties had their borders defined
while Maine was still part of Massachusetts, and hence are older than the state itself. Even after 1820, the exact location of the northern border of Maine was
disputed with Britain, until the question was settled and the northern counties signed their final official form, the Webster - Ashburton Treaty, signed in
1842. Almost all of Aroostook County was disputed land until the treaty was signed.
</item 11>

<item 12>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 12>

<item 13>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 13>

<item 14>
Amman Governorate
The Amman Governorate has the largest population of the 12 governorates of Jordan. It borders Zarqa Governorate to the north and north east, the governorates of
Balqa and Madaba to the west, Karak and Ma'an governorates to the south. It also shares an international border with Saudi Arabia from the east.
</item 14>

<item 15>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 15>

<item 16>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 16>

<item 17>
Tunes, Norway
Tunes is a village in Bergen municipality, Norway. It is a part of the urban area Indre Arna, which has a population of 6,166.
</item 17>

<item 18>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 18>

<item 19>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 19>

<item 20>
Jonathan Alder High School
Jonathan Alder High School is an NCA accredited public high school located in Plain City, Ohio. It is the only high school in the Jonathan Alder Local School
District. The school, as well as the district, are named after Jonathan Alder, the first white settler in Madison County.
</item 20>

<item 21>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 21>

<item 22>
Katrineholm
Katrineholm ( ) is a locality and the seat of Katrineholm Municipality, Södermanland County, Sweden with 21,993 inhabitants in 2010. It is located in the inland
of Södermanland and is the third largest urban area in the county after Eskilstuna and county seat Nyköping.
</item 22>

<item 23>
E Township, Maine
E is an unincorporated township located in Aroostook County, Maine, United States. It is part of the Central Aroostook Unorganized Territory and borders the
towns of Blaine to the east and Westfield to the north. As of the 1990 census, when it was still organized as a plantation, E Plantation had 64 residents.
However, in 1990 its residents decided to disorganize the community and give up control to the state in an effort to reduce taxes. K–12 education for the
community is provided by Maine School Administrative District 42, which also serves neighboring Blaine and Mars Hill. However, because E Plantation withdrew
from the school district following its disorganization, its students are tuitioned.
</item 23>

<item 24>
Hazelton, Idaho
Hazelton is a city in Jerome County, Idaho, United States. The population was 753 at the 2010 census. It is part of the Twin Falls, Idaho Micropolitan
Statistical Area.
</item 24>

<item 25>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 25>

<item 26>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 26>

<item 27>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 27>

<item 28>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 28>

<item 29>
Holden (Verran)
Holden is a lake in the municipality of Verran in Trøndelag county, Norway. It is located about west of the village of Malm and about north of the village of
Follafoss. The lake has a dam on the southern end to control the water for hydroelectric power. The lake flows out into the Follaelva river which flows into the
Trondheimsfjord at the village of Follafoss.
</item 29>

<item 30>
Åsane (municipality)
Åsane is a former municipality in Hordaland county, Norway. The municipality existed from 1904 until 1972. The municipality encompassed the northern part of the
Bergen Peninsula, roughly corresponding to the present-day borough of Åsane in the city-municipality of Bergen. The administrative centre of the municipality
was the village of Eidsvåg. The main church for the municipality was Åsane Church. Historically, the area was called "Aasene", but with spelling reforms in the
Norwegian language, the modern spelling has been "Åsane" since about 1920.
</item 30>

<item 31>
Ives Estates, Florida
Ives Estates is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 17,586 at the 2000 census.
</item 31>

<item 32>
Kornsjø
Kornsjø is a village in Enningdalen in Halden, Norway on the border to Sweden. The village has 250 residents (2001). At Kornsjø is the border crossing for the
railway lines the Østfold Line (Norway) and the Norway/Vänern Line (Sweden). Previously change of crew was performed at Kornsjø Station, but this has since been
closed.
</item 32>

<item 33>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 33>

<item 34>
Charles E. Jefferson
Charles E. Jefferson is a former Democratic member of the Illinois House of Representatives, who represented the 67th District from April 2001 to July 2014. He
served as Assistant Majority Leader. He resigned from the Illinois House of Representatives July 1, 2014. He was a member of the Winnebago County Board prior to
serving as a State Representative.
</item 34>

<item 35>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 35>

<item 36>
Jackpine Remnant Provincial Park
Jackpine Remnant Provincial Park is a provincial park in British Columbia, Canada, in the area of the community of Fort Nelson. The park, which is in area,
protects one of the few remaining jackpine stands in the Fort Nelson area. The park is near the crossing of BC Highway 77 (Fort Nelson-Fort Simpson, Northwest
Territories highway) over the Fort Nelson River, northwest of the town.
</item 36>

<item 37>
Enos Bronson
Enos Bronson (March 31, 1774–April 22, 1823) was an American writer and newspaper publisher. A graduate of Yale College, he became the first head of the newly
founded Deerfield Academy.
</item 37>

<item 38>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 38>

<item 39>
Kexholm County
Kexholm County (, ) was a county of the Swedish Empire from 1634 to 1721, when the southern part was ceded to the Russian Empire in the Treaty of Nystad. The
capital of the county was Kexholm (), which today is Priozersk.
</item 39>

<item 40>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 40>

<item 41>
Notus, Idaho
Notus is a small rural city in Canyon County, Idaho, United States. The population was 531 at the 2010 census and is the smallest town out of the eight in
Canyon County. It is part of the Boise City–Nampa, Idaho Metropolitan Statistical Area.
</item 41>

<item 42>
Weston, Dunn County, Wisconsin
Weston is a town in Dunn County, Wisconsin, United States. The population was 630 at the 2000 census. The unincorporated communities of Comfort and Weston are
located in the town. The unincorporated community of Hatchville is also located partially in the town.
</item 42>

<item 43>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 43>

<item 44>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 44>

<item 45>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 45>

<item 46>
Lockridge, Iowa
Lockridge is a city in Jefferson County, Iowa, United States. The population was 268 at the 2010 census. Lockridge was one of the communities considered for the
county seat in 1839, but lost out to Fairfield, Iowa.
</item 46>

<item 47>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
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
Esperance, Washington
Esperance is a census-designated place (CDP) in Snohomish County, Washington, United States. Esperance is an enclave of the city of Edmonds, WA. The population
was 3,601 at the 2010 census.
</item 49>

<item 50>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 50>

<item 51>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 51>

<item 52>
Caspar Westervelt House
The Caspar Westervelt House is located in Teaneck, Bergen County, New Jersey, United States. The house was built in 1763 and was added to the National Register
of Historic Places on January 10, 1983.
</item 52>

<item 53>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 53>

<item 54>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 54>

<item 55>
North East Side (Denver)
The North East Side (Denver), is a region/area located in both Denver County and Adams County. The neighborhoods located within Denver's north east side are
Elyria-Swansea, Commerce City, and Derby. As of the 2007 Denver Piton Foundation and the United States Census Bureau, the region/area had a total population of
53,541 people.
</item 55>

<item 56>
Dolores, Colorado
The Town of Dolores is a Statutory Town in Montezuma County, Colorado, United States. The population was 936 at the 2010 census. It is one of three incorporated
municipalities in the county.
</item 56>

<item 57>
Fort Davis, Texas
Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
</item 57>

<item 58>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 58>

<item 59>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 59>

<item 60>
Stockton Springs, Maine
Stockton Springs is a town in Waldo County, Maine, United States. The population was 1,591 at the 2010 census. Stockton Springs is home to Fort Point State Park
and Fort Point Light, both located on Fort Point, a peninsula on Cape Jellison.
</item 60>

<item 61>
Correll, Minnesota
Correll is a city in Big Stone County, Minnesota, United States. The population was 34 at the 2010 census. Correll was likely named for a railroad official.
</item 61>

<item 62>
Jones Point, New York
Jones Point is a hamlet located in the town of Stony Point in Rockland County in the state of New York, United States. Located north of Tomkins Cove; east of
Bear Mountain State Park; south of Iona Island; and west of the Hudson River. It is directly across the Hudson River from the city of Peekskill and lies at the
foot of Dunderberg Mountain.
</item 62>

<item 63>
Johnson Village, Colorado
Johnson Village is a small unincorporated community and census-designated place located in central Chaffee County, Colorado, in the United States. As of the
2010 census it had a population of 246.
</item 63>

<item 64>
Reykjavík
Reykjavík is by far the largest and most populous settlement in Iceland. The municipality of Reykjavík had a population of 128,793 on 1 January 2019; that is
36% of the country's population. The Capital Region, which includes the capital and six municipalities around it, was home to 228,231 people; that is over 63%
of the country's population.On 1 January 2018, of the city's population of 126,041, immigrants of the first and second generation numbered 20,910 (16.6%),
increasing from 12,352 (10.4%) in 2008 and 3,106 (2.9%) in 1998.
</item 64>

<item 65>
Ammerud
Ammerud is a part of Grorud Borough in Oslo, Norway known for its large Le Corbusier style housing blocks. The borough administration is located here.
</item 65>

<item 66>
Niels Juel
Niels Juel was born the son of Erik Juel and Sophie Sehested, both of whom were descended from Danish nobility, who lived in Jutland where the father had a
career as a local functionary and judge. He was the brother of the diplomat Jens Juel (1631–1700). Niels Juel was born in Christiania, Norway, where his family
sought refuge during the 1627 invasion of Jutland during the Thirty Years' War, while his father took part in the defense of the country at home. The following
year after the occupation had ended, the family was reunited in Jutland. From 1635 to 1642, Juel was brought up by his aunt Karen Sehested (1606–1672) at the
Stenalt estate near Randers.
</item 66>

<item 67>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 67>

<item 68>
Maxwell Land Grant
The Maxwell Land Grant, also known as the Beaubien-Miranda Land Grant, was a Mexican land grant in Colfax County, New Mexico and part of adjoining Las Animas
County, Colorado. This 1841 land grant was one of the largest contiguous private landholdings in the history of the United States. The New Mexico towns of
Cimarron, Colfax, Dawson, Elizabethtown, French, Lynn, Maxwell, Miami, Raton, Rayado, Springer, Ute Park and Vermejo Park, came to be located within the grant,
as well as numerous other towns that are now ghost towns.
</item 68>

<item 69>
Bergen, North Dakota
Bergen is a city in McHenry County, North Dakota, United States. The population was just 7 at the 2010 Census. It is part of the Minot Micropolitan Statistical
Area. Bergen was founded in 1905 and named after Bergen, Norway.
</item 69>

<item 70>
Jacksonville, Florida
Jacksonville is the largest city by population in the U.S. state of Florida, and the largest city by area in the contiguous United States. It is the county seat
of Duval County, with which the city government consolidated in 1968. Consolidation gave Jacksonville its great size and placed most of its metropolitan
population within the city limits; with an estimated population of 853,382 in 2014, it is the most populous city proper in Florida and the Southeast, and the
12th most populous in the United States. Jacksonville is the principal city in the Jacksonville metropolitan area, with a population of 1,345,596 in 2010.
</item 70>

<item 71>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 71>

<item 72>
Horicon, New York
Horicon is a town in Warren County, New York, United States. It is part of the Glens Falls Metropolitan Statistical Area. Horicon's population was 1,389 at the
2010 census.
</item 72>

<item 73>
Snettisham, Juneau
Snettisham is a locale and former populated place in the City and Borough of Juneau, Alaska, United States. Based on the mainland coast of Stephens Passage, it
is southeast of the city of Juneau. The area was named by George Vancouver in 1794; the bay on which Snettisham was located (Port Snettisham) was named for the
town of Snettisham in England. It was established as a gold- and silver-mining camp around 1895, its operations being linked to those in the immediate Juneau
area, and it remained a small harbor village until 1926. The United States Department of the Treasury designated Snettisham as one of several of Alaska's
"special" landing places for vessels carrying "coal, salt, railroad iron, and other like items in bulk". The designation was meant to encourage the construction
of facilities to accommodate these shipments, thus stimulating creation and growth of local businesses.
</item 73>

<item 74>
Leonhard Seppala
Leonhard Seppala was born in the village of Skibotn in Storfjord municipality, Troms county, Norway. He was the oldest-born child of father Isak Isaksson
Seppälä (of Swedish descent) and Anne Henriksdatter (of Finnish Norwegian Kven descent). His father's family name is of Finnish origin. When Seppala was two
years old, his family moved within Troms county to nearby Skjervøy municipality on the island of Skjervøya. While in Skjervøy, his father worked as a blacksmith
and fisherman, building up a relatively large estate. Seppala initially followed in his father's footsteps as both a blacksmith and a fisherman. However, he
emigrated to Alaska during the Nome gold rush of the 1900s. His friend Jafet Lindeberg had returned from Alaska and convinced Seppala to come to work for his
mining company in Nome.
</item 74>

<item 75>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 75>

<item 76>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 76>

<item 77>
Vatsvatnet
Vatsvatnet is a lake in the municipality of Vindafjord in Rogaland county, Norway. The lake lies south of the European route E134 highway and north of the
village of Vats. The long, narrow lake is long, and has a maximum width of . The primary outflow of the lake is the river Åmselva which flows south into the
Vatsfjorden.
</item 77>

<item 78>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 78>

<item 79>
Storavatnet
Storavatnet is a lake just southwest of the village of Loddefjord in Bergen, Hordaland county, Norway. The long lake is located in the borough of Laksevåg, west
of the city center of Bergen.
</item 79>

<item 80>
J. Stuart Wells House
J. Stuart Wells House, now the Ernest H. Parsons Funeral Home, is a historic home located at Binghamton in Broome County, New York, USA. It was built in
1867-1870 and designed by the noted New York State architect Isaac G. Perry. It is a -story brick dwelling on a cut stone foundation and topped by a hipped,
cross-gabled roof. It was expanded in the 1940s-1950s and features a wrap-around porch. Also on the property is a 2-story brick carriage house.
</item 80>

<item 81>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 81>

<item 82>
Eidsvåg Church
Eidsvåg Church () is a parish church in Bergen municipality in Hordaland county, Norway. It is located in the Eidsvåg neighborhood in the city of Bergen. The
church is part of the Eidsvåg parish in the Arna og Åsane deanery in the Diocese of Bjørgvin. The large, white, concrete church was built in 1981 by the
architectural firm "Lund + Slaatto Arkitekter". The church is a large cube shape, and it seats 300 people, and the main sanctuary is expandable up to 550
people.
</item 82>

<item 83>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 83>

<item 84>
Ute Cemetery
Ute Cemetery, known as Evergreen Cemetery in the 19th century, is located on Ute Avenue in Aspen, Colorado, United States. It is a small, overgrown parcel with
approximately 200 burials. In 2002 it was listed on the National Register of Historic Places.
</item 84>

<item 85>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 85>

<item 86>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 86>

<item 87>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 87>

<item 88>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 88>

<item 89>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 89>

<item 90>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 90>

<item 91>
John C. Petersen
John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State
Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed
by a Democrat).
</item 91>

<item 92>
Anita, Iowa
Anita is a city in Cass County, Iowa, United States, platted in 1869 and incorporated in 1875. The population was 972 at the 2010 census. Lake Anita State Park
is located just outside the town.
</item 92>

<item 93>
John Anderson Lodge
The John Anderson Lodge is an historic site in Ormond Beach, Florida, United States, built for Ormond Beach promoter John Anderson (1853–1911). It is located at
71 Orchard Lane. On September 6, 1989, it was added to the U.S. National Register of Historic Places.
</item 93>

<item 94>
Närke and Värmland County
Närke and Värmland County () was the earlier name of Örebro County in Sweden, between 1634 and 1779. In that year Värmland ceded to form Värmland County. Since
Närke only corresponded the southern part of the remaining territory and the name was changed to reflect the city where the Governor resided, namely Örebro.
</item 94>

<item 95>
Ledyard Bridge
The Ledyard Bridge crosses the Connecticut River to connect Hanover, New Hampshire to Norwich, Vermont. It is the third bridge at this crossing to bear the name
of the adventurer John Ledyard.
</item 95>

<item 96>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 96>

<item 97>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 97>

<item 98>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 98>

<item 99>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 99>

<item 100>
Almond Township, Big Stone County, Minnesota
Almond Township is a township in Big Stone County, Minnesota, United States. The population was 190 as of the 2000 census. Almond Township was organized in
1880.
</item 100>
=== END ITEM id=61d30b4cb8b0b832 ===
