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

=== ITEM id=77a445a47d89684a ===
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
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 1>

<item 2>
Linda Rampell
Linda Rampell, born 5 December 1971, in Stockholm, Sweden, is a Swedish design theorist, critic, lecturer and author. She holds a Ph.D. at Lund University. In
her Ph.D. thesis she deconstructs the modernist discourse of nationalist design in Sweden. In her postdoctoral research project "Homo Capitalistes", she
concludes that ”the only ism after postmodernism is consumerism”, and that the postmodern condition has become a "shopmodern condition", in which aesthetics and
economics have merged into "aesthetonomics", which defines an economy of seeing evaluating how much a being is worth. Rampell is a member of International
Association of Art Critics (AICA) and has written articles, essays and books on the subject design theory.
</item 2>

<item 3>
Father of Four in the Country
Father of Four in the Country () is a 1955 Danish family film directed by Alice O'Fredericks. It was produced under the ASA Film studio banner.
</item 3>

<item 4>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 4>

<item 5>
Elsa Brändström
Elsa Brändström was born in Saint Petersburg, Russia. She was the daughter of the Military Attaché at the Swedish Embassy, Edvard Brändström (1850-1921) and his
wife Anna Wilhelmina Eschelsson (1855-1913). In 1891, when Elsa was three years old, Edvard Brändström and his family returned to Sweden. In 1906, Brändström,
now a General, became the Swedish Ambassador at the court of Tsar Nicholas II and returned to St Petersburg.
</item 5>

<item 6>
Elza Ibrahimova
She also composed romances, Sonatas and Quartets. The composer's works "Ey vətən" (sung by Rashid Behbudov) described Azerbaijan all over the world. She wrote
music to the hundreds of poems of Azerbaijan poets and tens of poetic examples in Russian.
</item 6>

<item 7>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 7>

<item 8>
Comet in Moominland
Comet in Moominland (Swedish: "Kometjakten" / "Mumintrollet på kometjakt" / "Kometen kommer") is the second in Finnish author Tove Jansson's series of Moomin
books. Published in 1946, it marks the first appearance of several main characters, such as Snufkin and the Snork Maiden.
</item 8>

<item 9>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 9>

<item 10>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer. He is best known for his work scoring many episodes of "The Simpsons", of
which he had been the sole composer between 1990 and 2017. Clausen has scored or orchestrated music for more than 30 films and television shows, including
"Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off". Clausen received an Honorary Doctorate of Music from the prestigious Berklee College of
Music in 1996.
</item 10>

<item 11>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 11>

<item 12>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 12>

<item 13>
Ann Jäderlund
Ann Jäderlund (born 1955) is a Swedish poet and playwright. She made her literary debut in 1985 with the poetry collection "Vimpelstaden". Other collections are
"Snart går jag i sommaren ut" from 1990 and "I en cylinder i vattnet av vattengråt" from 2006. She was awarded the Dobloug Prize in 2004.
</item 13>

<item 14>
Peter Winter
Peter Winter (baptized 28 August 1754 – 17 October 1825) was a German opera composer who followed Mozart and preceded Weber, acting as a bridge between the two
in the development of German opera. (His name is sometimes given as Peter von Winter.)
</item 14>

<item 15>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 15>

<item 16>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 16>

<item 17>
Classical music
Classical music has often incorporated elements or material from popular music of the composer's time. Examples include occasional music such as Brahms' use of
student drinking songs in his Academic Festival Overture, genres exemplified by Kurt Weill's The Threepenny Opera, and the influence of jazz on early- and
mid-20th-century composers including Maurice Ravel, exemplified by the movement entitled "Blues" in his sonata for violin and piano. Certain postmodern,
minimalist and postminimalist classical composers acknowledge a debt to popular music.
</item 17>

<item 18>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 18>

<item 19>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 19>

<item 20>
Infruset
On October 28, 2012, the first public performance of "Infruset" was celebrated as cinema event with broadcasts in cinemas and theaters in Sweden, Germany and
Switzerland. The premiere consisted of two parts – a biography of Gustaf Fröding and interviews with band members, and the live performance of the new songs.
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
Niels Juel
Niels Juel was born the son of Erik Juel and Sophie Sehested, both of whom were descended from Danish nobility, who lived in Jutland where the father had a
career as a local functionary and judge. He was the brother of the diplomat Jens Juel (1631–1700). Niels Juel was born in Christiania, Norway, where his family
sought refuge during the 1627 invasion of Jutland during the Thirty Years' War, while his father took part in the defense of the country at home. The following
year after the occupation had ended, the family was reunited in Jutland. From 1635 to 1642, Juel was brought up by his aunt Karen Sehested (1606–1672) at the
Stenalt estate near Randers.
</item 22>

<item 23>
La La La (Never Give It Up)
"La La La (Never Give It Up)" is the debut single by Swedish singer and songwriter September. It was released on 2 June 2003 on Stockholm Records and is
featured on September's self-titled debut album, released in 2004. "La La La (Never Give It Up)" peaked at #8 on the Swedish single chart. As of December 2007,
it is ranked as #653 on Best place of all time on the Swedish charts.
</item 23>

<item 24>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 24>

<item 25>
Hermine Kittel
Hermine Kittel (December 2, 1879 – April 7, 1948) was an Austrian contralto from Vienna. She studied singing with Amalie Materna in Vienna. She made her
operatic debut in 1897 in Ljubljana. Kittle first sang under Gustav Mahler at the Vienna Hofoper (Vienna State Opera) and later premiered in a revision of
"Ariadne auf Naxos". She sang at the Bayreuth Festival in 1902 and 1908, where she sang Erda in "Der Ring des Nibelungen". She also sang at the Salzburg
Festival, where she often played Marcellina in "The Marriage of Figaro".
</item 25>

<item 26>
Sunshine in the Rain
"Sunshine in the Rain" is an electronica song performed by Swedish band BWO. The song was released as a sixth single from their first album, Prototype in
Sweden, on 15 September 2005.
</item 26>

<item 27>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 27>

<item 28>
Jennifer Higdon
Jennifer Higdon (born December 31, 1962) is an American composer of classical music and composition teacher. She has received many awards including the 2010
Pulitzer Prize in Music for her Violin Concerto and a 2009 Grammy Award for Best Contemporary Classical Composition for her Percussion Concerto.
</item 28>

<item 29>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 29>

<item 30>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 30>

<item 31>
Lisa Tetzner
Lisa Tetzner (born in Zittau, Saxony on 10 November 1894; died on 2 July 1963 in Carona, Switzerland) was a German-born Swiss children's book writer known for
her work with fairy-tales. In 1924 she married Kurt Held, a Jewish Communist.
</item 31>

<item 32>
Melodifestivalen 2003
Melodifestivalen 2003 was the selection for the 43rd song to represent Sweden at the Eurovision Song Contest. It was the 42nd time that this system of picking a
song had been used. Five semi-finals had taken place to select the ten songs for the final, in Jönköping, Gothenburg, Luleå, Sundsvall and a Second Chance round
in Stockholm. The final was broadcast on SVT1 and Sveriges Radio's P4 network. The show was watched by 1,230,751 people.
</item 32>

<item 33>
Rain on the Window
Rain on the Window is an album by English saxophonist John Surman with organist Howard Moody recorded in 2006 and released on the ECM label.
</item 33>

<item 34>
Violin Concerto (Nielsen)
Carl Nielsen's Concerto for Violin and orchestra, op. 33 [D.F.61] was written for Hungarian violinist Dr. Emil Telmányi, Nielsen's son-in-law, in 1911. The
concerto has three movements , including a slow prelude.
</item 34>

<item 35>
Sonata for Microtonal Piano (Ben Johnston)
Sonata for Microtonal Piano is a sonata for specifically microtonally tuned piano by Ben Johnston written in 1964 (see also just intonation). When the movements
are played in an alternate order the piece is titled Grindlemusic.
</item 35>

<item 36>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 36>

<item 37>
Gustaf Skarsgård
Gustaf Skarsgård was born in Stockholm, Sweden, to Swedish actor Stellan Skarsgård and his first wife, My, a physician. He has five siblings: Alexander, Sam,
Bill, Eija and Valter, and two half-brothers Ossian and Kolbjörn from his father's second wife, Megan Everett. Alexander, Bill, and Valter are also actors. His
godfather is Swedish actor Peter Stormare.
</item 37>

<item 38>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 38>

<item 39>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 39>

<item 40>
Stuart Mitchell
Stuart Mitchell (21 December 1965 – August 2018) was a Scottish pianist and composer, best known for his "Seven Wonders Suite" (2001). "The Seven Wonders Suite"
has been recorded by The Prague Symphony Orchestra conducted by Mario Klemens. A performance of part of the suite was performed in The Dvorak Hall in Prague in
2005. This major symphonic work has placed Mitchell in The Classic FM Hall of Fame since 2005, and is regularly requested by their listeners.
</item 40>

<item 41>
När hela världen ser på
När hela världen ser på was released on 10 May 1998 and is an album from Swedish pop and country singer Jill Johnson. The album peaked at #37 at the Swedish
album chart.
</item 41>

<item 42>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 42>

<item 43>
Maurice Steger
In addition, Maurice Steger has recorded several albums, many of which have been crowned with international awards, including Vivaldi's concertos for recorder,
the Telemann flute quartets for Deutsche Grammophon (with Reinhard Goebel and the Musica Antiqua Köln). Steger records for harmonia mundi. He won the most
important classical awards for his projects, the solo concerts of Telemann with the Akademie für Alte Musik Berlin and the album Giuseppe Sammartini (2007) with
his own consort. The latest recordings are an album of early Baroque music, "Venezia 1625", a dazzling CD with Corelli Concertos "Mr. Corelli in London" and
"Una Follia di Napoli" with Concertos by Southern Italian Composers (2013).
</item 43>

<item 44>
The Mother (How I Met Your Mother)
The story of how Ted met The Mother is the framing device behind the series; many facts about her are revealed throughout the series, including the fact that
Ted once unwittingly owned her umbrella before accidentally leaving it behind in her apartment. Ted and The Mother meet at the Farhampton train station
following Barney Stinson and Robin Scherbatsky's wedding; this scene is shown in ``Last Forever '', the series finale. The Mother's death from an unspecified
terminal illness in 2024, also revealed in the series finale, received a mixed reaction from fans.
</item 44>

<item 45>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 45>

<item 46>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 46>

<item 47>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 47>

<item 48>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 48>

<item 49>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 49>

<item 50>
August Rush
Except for ``Dueling Guitars '', all of August's guitar pieces were played by American guitarist - composer Kaki King. King's hands are used in close - ups for
August Rush.
</item 50>

<item 51>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 51>

<item 52>
Hagar Olsson
Alli Hagar Olsson (born 16 September 1893 in Kustavi, dead 21 February 1978 in Helsinki) was a Swedish-speaking Finnish writer, literary critic, playwright and
translator.
</item 52>

<item 53>
Don't You Worry Child
``Do n't You Worry Child ''Single by Swedish House Mafia featuring John Martin from the album Until Now Released 14 September 2012 Format Digital download
Recorded 2011 -- 2012 Genre Progressive house Length 3: 32 (radio edit) 6: 43 (extended mix) Label Virgin EMI Polydor Songwriter (s) Axel Hedfors Steve Angello
Sebastian Ingrosso John Martin Lindström Michel Zitron Producer (s) Swedish House Mafia Swedish House Mafia singles chronology`` Greyhound'' (2012) ``Do n't You
Worry Child ''(2012)`` Greyhound'' (2012) ``Do n't You Worry Child ''(2012) John Martin singles chronology`` Save the World'' (2011) Save the World 2011 ``Do
n't You Worry Child ''(2012) Do n't You Worry Child2012`` Reload'' (2013) Reload 2013
</item 53>

<item 54>
Frédéric Chopin
The two mature piano sonatas (No. 2, Op. 35, written in 1839 and No. 3, Op. 58, written in 1844) are in four movements. In Op. 35, Chopin was able to combine
within a formal large musical structure many elements of his virtuosic piano technique—"a kind of dialogue between the public pianism of the brilliant style and
the German sonata principle". The last movement, a brief (75-bar) perpetuum mobile in which the hands play in unmodified octave unison throughout, was found
shocking and unmusical by contemporaries, including Schumann. The Op. 58 sonata is closer to the German tradition, including many passages of complex
counterpoint, "worthy of Brahms" according to the music historians Kornel Michałowski and Jim Samson.
</item 54>

<item 55>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 55>

<item 56>
Francesca Vanini-Boschi
Francesca Vanini-Boschi (died 1744) was an Italian contralto singer of the 18th century. She is best remembered for her association with the composer George
Frideric Handel, for whom she sang both in Italy and in London.
</item 56>

<item 57>
Melodifestivalen 1973
Melodifestivalen 1973 was the selection for the 14th song to represent Sweden at the Eurovision Song Contest. It was the 13th time that this system of picking a
song had been used. 10 songwriters were selected by SVT for the competition. The final was broadcast on TV1 but was not broadcast on radio.
</item 57>

<item 58>
Vi på Saltkråkan
Vi på Saltkråkan (We on Seacrow Island) is a Swedish TV series in 13 25-minute episodes from 1964. The script for the series was written by Astrid Lindgren, who
later re-wrote it as a book, also titled "Vi på Saltkråkan" (published in English as "Seacrow Island" in 1964). Astrid Lindgren was closely involved in the
filming and editing of the series, which took place on Norröra in the Stockholm archipelago. The series was produced and directed by Olle Hellbom.
</item 58>

<item 59>
Flute sonata in E minor (HWV 379)
The Flute sonata in E minor (HWV 379) was composed (circa 1727-28) by George Frideric Handel for flute and keyboard (harpsichord). The work is also referred to
as "Opus 1 No. 1a", and was first published in 1879 by Chrysander. Other catalogues of Handel's music have referred to the work as HG xxvii,2; and HHA iv/3,2.
</item 59>

<item 60>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 60>

<item 61>
Little Green (song)
"Little Green" is a song composed and performed by Joni Mitchell. It is the third track on her 1971 album "Blue".
</item 61>

<item 62>
Marie Bigot
Marie Bigot (3 March 1786– 16 September 1820) was a French piano teacher whose full name was Marie Kiéné Bigot de Morogues. As a composer she is best known for
her sonatas and études.
</item 62>

<item 63>
Frédéric Chopin
Sand, in a letter to Grzymała of June 1838, admitted strong feelings for the composer and debated whether to abandon a current affair in order to begin a
relationship with Chopin; she asked Grzymała to assess Chopin's relationship with Maria Wodzińska, without realising that the affair, at least from Maria's
side, was over.
</item 63>

<item 64>
Jag tror på sommaren
Jag tror på sommaren is a summertime song written by Stig Olin, and recorded by Mats Olin and released as a single in 1967. The Mats Olin recording beame a
Svensktoppen hit for 12 weeks between 21 May-6 August 1967.
</item 64>

<item 65>
When Spirits Are Calling My Name
The song "When Spirits Are Calling My Name" (original Swedish title "När vindarna viskar mitt namn", literally translated as "When the Winds Whisper My Name")
was performed by Roger Pontare in the 2000 Eurovision Song Contest, in which Pontare represented Sweden.
</item 65>

<item 66>
Hans Mathisen
Hans Mathisen (born 27 July 1967 in Sandefjord, Norway) is a Norwegian Jazz guitarist, educated on the Jazzprogram at Trondheim musikkonservatorium (1988–90),
well known for his Pat Metheny and Wes Montgomery inspired performances. He is the brother of Jazz musicians Per Mathisen (bass), Nils Mathisen (keyboards,
guitar and violon) and Ole Mathisen (saxophone and clarinet).
</item 66>

<item 67>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 67>

<item 68>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 68>

<item 69>
I Remember Love
"I Remember Love" is a song written by Peter Hallström and Sarah Dawn Finer, and performed by Sarah Dawn Finer at Melodifestivalen 2007. The song participated
in the semifinal in Gävle on 24 February 2007, and reached the finals in the Stockholm Globe Arena on 10 March 2007, where it ended up 4th.
</item 69>

<item 70>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 70>

<item 71>
La naissance d'Osiris
La naissance d'Osiris, ou La fête Pamilie ("The Birth of Osiris, or The Festival of Pamylia") is a one-act opera by Jean-Philippe Rameau, first performed on 12
October 1754 at Fontainebleau to celebrate the birth of the future King Louis XVI. The libretto is by Rameau's frequent collaborator Louis de Cahusac. Cahusac
styled the work a "ballet allégorique" ("allegorical ballet"), but it is usually categorised as an "acte de ballet". Its slender plot tells of Jupiter's
announcement to a group of Egyptian shepherds of the birth of the god Osiris, who symbolises the baby prince. The piece may have started life as part of a
larger work, "Les beaux jours de l'Amour", an "opéra-ballet" Rameau and Cahusac planned but never completed for reasons which are still uncertain.
</item 71>

<item 72>
Her Mother's Hope
Her Mother's Hope is a fictional romance novel written by Francine Rivers in 2010. The novel made the New York Time's Best Sellers List in April 2010.
</item 72>

<item 73>
André Jolivet
André Jolivet (, 8 August 1905 – 20 December 1974) was a French composer. Known for his devotion to French culture and musical thought, Jolivet drew on his
interest in acoustics and atonality, as well as both ancient and modern musical influences, particularly on instruments used in ancient times. He composed in a
wide variety of forms for many different types of ensembles.
</item 73>

<item 74>
Jonas Anderson
Jonas Anderson is a Swedish singer known in Thailand for singing "lookthung" or Thai country/folk music. He has released five solo albums so far (2012) and
three duet albums with fellow non-Thai lookthung singer, Christy Gibson.
</item 74>

<item 75>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 75>

<item 76>
Scanderbeg (opera)
Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first
performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been
preserved, only fragments of the original score remain.
</item 76>

<item 77>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 77>

<item 78>
Cosette
Cosette is a fictional character in the novel "Les Misérables" by Victor Hugo and in the many adaptations of the story for stage, film, and television. Her
birth name, Euphrasie, is only mentioned briefly. As the orphaned child of an unmarried mother deserted by her father, Hugo never gives her a surname. In the
course of the novel, she is mistakenly identified as "Ursule", "Lark", or "Mademoiselle Lanoire".
</item 78>

<item 79>
Hem till Midgård
Hem till Midgård ("Home to Midgard") is a Swedish sit-com which ran on TV4 in Sweden during 2003. The name is a pun of the classic Swedish TV-series "Hem till
byn" as well as "Emmerdale" which is known as "Hem till gården" ("Home to the farm") in Sweden.
</item 79>

<item 80>
Chromatic Fantasia and Fugue
The Chromatic Fantasia and Fugue in D minor, , is a work for harpsichord by Johann Sebastian Bach. Bach probably composed it during his time in Köthen from 1717
to 1723. The piece was already regarded as a unique masterpiece during his lifetime. It is now often played on piano.
</item 80>

<item 81>
Frédéric Chopin
Chopin's tombstone, featuring the muse of music, Euterpe, weeping over a broken lyre, was designed and sculpted by Clésinger. The expenses of the funeral and
monument, amounting to 5,000 francs, were covered by Jane Stirling, who also paid for the return of the composer's sister Ludwika to Warsaw. Ludwika took
Chopin's heart in an urn, preserved in alcohol, back to Poland in 1850.[n 9] She also took a collection of two hundred letters from Sand to Chopin; after 1851
these were returned to Sand, who seems to have destroyed them.
</item 81>

<item 82>
Kamilla and the Thief
Kamilla and the Thief ("Kamilla og Tyven") is a Norwegian family movie from 1988 directed by Grete Salomonsen and produced by her husband Odd Hynnekleiv. The
movie is an adaption from a Norwegian children's novel by Kari Vinje, and is the first feature film of renowned Norwegian actor Dennis Storhøi and also stars
1980s pop idol Morten Harket in a minor role. "Kamilla and the Thief" was a huge success in Norway, selling half a million tickets (in a country of about 4
million people). It was so popular that a sequel was made, Kamilla and the Thief II, which was released the year after. In 2005 both movies were digitally
restored and released on DVD.
</item 82>

<item 83>
Marina Pettersson-Engström
Marina Pettersson-Engström (born 21 September 1987) is a Swedish footballer. She played as a centre back for Damallsvenskan club KIF Örebro DFF and the Sweden
women's national football team. After eleven seasons playing for KIF Örebro, she retired shortly after the conclusion of the 2015 season. Following the birth of
her child she agreed a return to Örebro ahead of the 2017 season.
</item 83>

<item 84>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 84>

<item 85>
A Summer to Remember
A Summer to Remember is a 1985 American family drama film written and directed by Robert Michael Lewis and starring James Farentino, Tess Harper and Louise
Fletcher.
</item 85>

<item 86>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 86>

<item 87>
Vytautas Bacevičius
Vytautas Bacevičius (born Vytautas Bacewicz in Łódź, Poland (then Russian Empire), 9 September 1905 – New York City, United States, 15 January 1970) was a
Lithuanian composer of radical and modernistic leanings. Most of his works are in an atonal idiom of his own devising. He developed a theory of 'cosmic music'
and came to regard Schoenberg's 12-note music as out-dated, regarding himself as a successor to Scriabin, André Jolivet and Varèse.
</item 87>

<item 88>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 88>

<item 89>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Tagore being directly involved in the creation of the song has been denied by some historians
like Indian Lipi Ghosh and Sri Lankan Sandagomi Coperahewa. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After returning
to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda College.
After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 89>

<item 90>
Groovy Little Summer Song
"Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from
his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
</item 90>

<item 91>
Mauro Scocco
Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco
was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist
since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
</item 91>

<item 92>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 92>

<item 93>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 93>

<item 94>
Du får göra som du vill
"Du får göra som du vill" is a song written by Patrik Isaksson and recorded by himself for his 1999 debut album "När verkligheten tränger sig på". The song was
awarded a Grammis award for "Song of the year 1999".
</item 94>

<item 95>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 95>

<item 96>
Catharina Wallenstedt
Catharina Wallenstedt was the daughter of Bishop Laurentius Olai Wallius and Catharina Tidemansdotter, and was alongside her siblings ennobled in 1650. She was
maid of honour to Queen Christina of Sweden in 1649–1655. In 1655 she married Edvard Ehrenstéen (died 1686). She was the mother-in-law to Nils Gyldenstolpe and
Arvid Horn.
</item 96>

<item 97>
Lisa Ekdahl (album)
Lisa Ekdahl is a 1994 Lisa Ekdahl studio album. For the album, she was awarded a Grammis Award in the "album of the year" category.
</item 97>

<item 98>
Terje Rypdal
Terje Rypdal (born 23 August 1947) is a Norwegian guitarist and composer. He has been an important member in the Norwegian jazz community, and has also given
show concerts with guitarists Ronni Le Tekrø and Mads Eriksen as "N3".
</item 98>

<item 99>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 99>

<item 100>
Let Your Spirit Fly
"Let Your Spirit Fly" is a song performed by Jan Johansen and Pernilla Wahlgren in Sweden's preselection for the Eurovision Song Contest, Melodifestivalen 2003.
The song finished in second place.
</item 100>
=== END ITEM id=77a445a47d89684a ===
