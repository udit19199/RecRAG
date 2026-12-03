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

=== ITEM id=166c91b8c304d8c7 ===
Gold sentences and facts:
Sentence 0: Jag tror på sommaren is a summertime song written by Stig Olin, and recorded by Mats Olin and released as a single in 1967. The Mats Olin recording beame a Svensktoppen hit for 12 weeks between 21 May-6 August 1967.
  Fact 0.0: Jag tror på sommaren is a summertime song.
  Fact 0.1: Jag tror på sommaren was written by Stig Olin.
  Fact 0.2: Jag tror på sommaren was recorded by Mats Olin.
  Fact 0.3: Jag tror på sommaren was released as a single in 1967.
  Fact 0.4: The Mats Olin recording of Jag tror på sommaren became a Svensktoppen hit for 12 weeks.
  Fact 0.5: The Mats Olin recording of Jag tror på sommaren was on the Svensktoppen chart between 21 May 1967 and 6 August 1967.
Sentence 1: He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
  Fact 1.0: Stig Olin was the father of actress Lena Olin.
  Fact 1.1: Stig Olin was the father of singer Mats Olin.
  Fact 1.2: Stig Olin was married to film actress Britta Holmberg.
  Fact 1.3: Stig Olin was married to film actress Helena Kallenbäck.

Retrieved items:
<item 1>
La La La (Never Give It Up)
"La La La (Never Give It Up)" is the debut single by Swedish singer and songwriter September. It was released on 2 June 2003 on Stockholm Records and is
featured on September's self-titled debut album, released in 2004. "La La La (Never Give It Up)" peaked at #8 on the Swedish single chart. As of December 2007,
it is ranked as #653 on Best place of all time on the Swedish charts.
</item 1>

<item 2>
Terje Rypdal
Terje Rypdal (born 23 August 1947) is a Norwegian guitarist and composer. He has been an important member in the Norwegian jazz community, and has also given
show concerts with guitarists Ronni Le Tekrø and Mads Eriksen as "N3".
</item 2>

<item 3>
Let Your Spirit Fly
"Let Your Spirit Fly" is a song performed by Jan Johansen and Pernilla Wahlgren in Sweden's preselection for the Eurovision Song Contest, Melodifestivalen 2003.
The song finished in second place.
</item 3>

<item 4>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 4>

<item 5>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 5>

<item 6>
André Jolivet
André Jolivet (, 8 August 1905 – 20 December 1974) was a French composer. Known for his devotion to French culture and musical thought, Jolivet drew on his
interest in acoustics and atonality, as well as both ancient and modern musical influences, particularly on instruments used in ancient times. He composed in a
wide variety of forms for many different types of ensembles.
</item 6>

<item 7>
Marie Bigot
Marie Bigot (3 March 1786– 16 September 1820) was a French piano teacher whose full name was Marie Kiéné Bigot de Morogues. As a composer she is best known for
her sonatas and études.
</item 7>

<item 8>
Groovy Little Summer Song
"Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from
his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
</item 8>

<item 9>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 9>

<item 10>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 10>

<item 11>
When Spirits Are Calling My Name
The song "When Spirits Are Calling My Name" (original Swedish title "När vindarna viskar mitt namn", literally translated as "When the Winds Whisper My Name")
was performed by Roger Pontare in the 2000 Eurovision Song Contest, in which Pontare represented Sweden.
</item 11>

<item 12>
Hagar Olsson
Alli Hagar Olsson (born 16 September 1893 in Kustavi, dead 21 February 1978 in Helsinki) was a Swedish-speaking Finnish writer, literary critic, playwright and
translator.
</item 12>

<item 13>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 13>

<item 14>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 14>

<item 15>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 15>

<item 16>
Melodifestivalen 1973
Melodifestivalen 1973 was the selection for the 14th song to represent Sweden at the Eurovision Song Contest. It was the 13th time that this system of picking a
song had been used. 10 songwriters were selected by SVT for the competition. The final was broadcast on TV1 but was not broadcast on radio.
</item 16>

<item 17>
Mauro Scocco
Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco
was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist
since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
</item 17>

<item 18>
Jag tror på sommaren
Jag tror på sommaren is a summertime song written by Stig Olin, and recorded by Mats Olin and released as a single in 1967. The Mats Olin recording beame a
Svensktoppen hit for 12 weeks between 21 May-6 August 1967.
</item 18>

<item 19>
Her Mother's Hope
Her Mother's Hope is a fictional romance novel written by Francine Rivers in 2010. The novel made the New York Time's Best Sellers List in April 2010.
</item 19>

<item 20>
Peter Winter
Peter Winter (baptized 28 August 1754 – 17 October 1825) was a German opera composer who followed Mozart and preceded Weber, acting as a bridge between the two
in the development of German opera. (His name is sometimes given as Peter von Winter.)
</item 20>

<item 21>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 21>

<item 22>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 22>

<item 23>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 23>

<item 24>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 24>

<item 25>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 25>

<item 26>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 26>

<item 27>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 27>

<item 28>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 28>

<item 29>
Linda Rampell
Linda Rampell, born 5 December 1971, in Stockholm, Sweden, is a Swedish design theorist, critic, lecturer and author. She holds a Ph.D. at Lund University. In
her Ph.D. thesis she deconstructs the modernist discourse of nationalist design in Sweden. In her postdoctoral research project "Homo Capitalistes", she
concludes that ”the only ism after postmodernism is consumerism”, and that the postmodern condition has become a "shopmodern condition", in which aesthetics and
economics have merged into "aesthetonomics", which defines an economy of seeing evaluating how much a being is worth. Rampell is a member of International
Association of Art Critics (AICA) and has written articles, essays and books on the subject design theory.
</item 29>

<item 30>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 30>

<item 31>
Hem till Midgård
Hem till Midgård ("Home to Midgard") is a Swedish sit-com which ran on TV4 in Sweden during 2003. The name is a pun of the classic Swedish TV-series "Hem till
byn" as well as "Emmerdale" which is known as "Hem till gården" ("Home to the farm") in Sweden.
</item 31>

<item 32>
Hans Mathisen
Hans Mathisen (born 27 July 1967 in Sandefjord, Norway) is a Norwegian Jazz guitarist, educated on the Jazzprogram at Trondheim musikkonservatorium (1988–90),
well known for his Pat Metheny and Wes Montgomery inspired performances. He is the brother of Jazz musicians Per Mathisen (bass), Nils Mathisen (keyboards,
guitar and violon) and Ole Mathisen (saxophone and clarinet).
</item 32>

<item 33>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 33>

<item 34>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 34>

<item 35>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 35>

<item 36>
Gustaf Skarsgård
Gustaf Skarsgård was born in Stockholm, Sweden, to Swedish actor Stellan Skarsgård and his first wife, My, a physician. He has five siblings: Alexander, Sam,
Bill, Eija and Valter, and two half-brothers Ossian and Kolbjörn from his father's second wife, Megan Everett. Alexander, Bill, and Valter are also actors. His
godfather is Swedish actor Peter Stormare.
</item 36>

<item 37>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 37>

<item 38>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 38>

<item 39>
Jennifer Higdon
Jennifer Higdon (born December 31, 1962) is an American composer of classical music and composition teacher. She has received many awards including the 2010
Pulitzer Prize in Music for her Violin Concerto and a 2009 Grammy Award for Best Contemporary Classical Composition for her Percussion Concerto.
</item 39>

<item 40>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 40>

<item 41>
Frédéric Chopin
Sand, in a letter to Grzymała of June 1838, admitted strong feelings for the composer and debated whether to abandon a current affair in order to begin a
relationship with Chopin; she asked Grzymała to assess Chopin's relationship with Maria Wodzińska, without realising that the affair, at least from Maria's
side, was over.
</item 41>

<item 42>
Ann Jäderlund
Ann Jäderlund (born 1955) is a Swedish poet and playwright. She made her literary debut in 1985 with the poetry collection "Vimpelstaden". Other collections are
"Snart går jag i sommaren ut" from 1990 and "I en cylinder i vattnet av vattengråt" from 2006. She was awarded the Dobloug Prize in 2004.
</item 42>

<item 43>
Du får göra som du vill
"Du får göra som du vill" is a song written by Patrik Isaksson and recorded by himself for his 1999 debut album "När verkligheten tränger sig på". The song was
awarded a Grammis award for "Song of the year 1999".
</item 43>

<item 44>
Frédéric Chopin
The two mature piano sonatas (No. 2, Op. 35, written in 1839 and No. 3, Op. 58, written in 1844) are in four movements. In Op. 35, Chopin was able to combine
within a formal large musical structure many elements of his virtuosic piano technique—"a kind of dialogue between the public pianism of the brilliant style and
the German sonata principle". The last movement, a brief (75-bar) perpetuum mobile in which the hands play in unmodified octave unison throughout, was found
shocking and unmusical by contemporaries, including Schumann. The Op. 58 sonata is closer to the German tradition, including many passages of complex
counterpoint, "worthy of Brahms" according to the music historians Kornel Michałowski and Jim Samson.
</item 44>

<item 45>
Comet in Moominland
Comet in Moominland (Swedish: "Kometjakten" / "Mumintrollet på kometjakt" / "Kometen kommer") is the second in Finnish author Tove Jansson's series of Moomin
books. Published in 1946, it marks the first appearance of several main characters, such as Snufkin and the Snork Maiden.
</item 45>

<item 46>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 46>

<item 47>
Infruset
On October 28, 2012, the first public performance of "Infruset" was celebrated as cinema event with broadcasts in cinemas and theaters in Sweden, Germany and
Switzerland. The premiere consisted of two parts – a biography of Gustaf Fröding and interviews with band members, and the live performance of the new songs.
</item 47>

<item 48>
I Remember Love
"I Remember Love" is a song written by Peter Hallström and Sarah Dawn Finer, and performed by Sarah Dawn Finer at Melodifestivalen 2007. The song participated
in the semifinal in Gävle on 24 February 2007, and reached the finals in the Stockholm Globe Arena on 10 March 2007, where it ended up 4th.
</item 48>

<item 49>
Catharina Wallenstedt
Catharina Wallenstedt was the daughter of Bishop Laurentius Olai Wallius and Catharina Tidemansdotter, and was alongside her siblings ennobled in 1650. She was
maid of honour to Queen Christina of Sweden in 1649–1655. In 1655 she married Edvard Ehrenstéen (died 1686). She was the mother-in-law to Nils Gyldenstolpe and
Arvid Horn.
</item 49>

<item 50>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 50>
=== END ITEM id=166c91b8c304d8c7 ===
