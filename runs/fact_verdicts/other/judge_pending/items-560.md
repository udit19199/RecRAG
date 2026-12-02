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

=== ITEM id=f63707bf9e198314 ===
Gold sentences and facts:
Sentence 0: Ballets by Pyotr Ilyich Tchaikovsky Swan Lake ( 1876 ) Sleeping Beauty ( 1889 ) The Nutcracker ( 1892 ) List of all compositions
  Fact 0.0: The list is titled Ballets by Pyotr Ilyich Tchaikovsky.
  Fact 0.1: Swan Lake, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1876.
  Fact 0.2: Sleeping Beauty, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1889.
  Fact 0.3: The Nutcracker, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1892.
  Fact 0.4: The text contains the label "List of all compositions".

Retrieved items:
<item 1>
The Sleeping Beauty (ballet)
This version has been performed by a number of central European ballet companies over the past two decades . Roles and original cast ( edit ) Role Mariinsky
1890 Bolshoi 1899 King Florestan Feliks Krzesiński ( Mathilde Kschessinska 's father ) Queen Giuseppina Cecchetti Princess Aurora , the Sleeping Beauty Carlotta
Brianza Lyubov Roslavleva Lilac Fairy Marie Petipa M. Grachevskaya Carabosse Enrico Cecchetti Vasiliy Geltser Prince Désiré Pavel Gerdt Ivan Khlyustin Bluebird
Enrico Cecchetti Princess Florine Varvara Nikitina The ballet 's premiere received more favorable accolades than Swan Lake from the press but Tchaikovsky never
had the luxury of being able to witness his work become an instant success in theatres outside of Russia . He died in 1893 .
</item 1>

<item 2>
The Sleeping Beauty (ballet)
Without intermissions ( as it appears on several CD sets ) , it lasts nearly three hours . It is nearly always cut . At the premiere , Tsar Alexander III
summoned Tchaikovsky to the imperial box . The Tsar made the simple remark ' Very nice , ' which seemed to have irritated Tchaikovsky , who had likely expected
a more favorable response . Instrumentation ( edit ) Strings : Violins I , Violins II , Violas , Cellos , Double Basses Woodwinds : Piccolo , 2 Flutes , 2 Oboes
, Cor Anglais , 2 Clarinets ( B ♭ , A ) , 2 Bassoons Brass : 4 Horns ( F ) , 2 Cornets ( B ♭ , A ) , 2 Trumpets ( B ♭ , A ) , 3 Trombones , Tuba Percussion :
Timpani , Triangle , Tambourine , Side Drum , Cymbals , Bass Drum , Tam - tam , Glockenspiel Other : 2 Harps , Piano Roles ( edit ) The Royal Court : King
Florestan XXIV Queen , his wife Princess Aurora , the Sleeping Beauty ,
</item 2>

<item 3>
The Sleeping Beauty (ballet)
1 in D major String Quartet No. 2 in F major String Quartet No. 3 in E ♭ minor Souvenir d'un lieu cher Piano Trio in A minor String Sextet in D minor ( Souvenir
de Florence ) Piano music Scherzo à la russe Souvenir de Hapsal The Seasons ( Les saisons ) Piano Sonata No.
</item 3>

<item 4>
The Sleeping Beauty (ballet)
The ballet scenario that Tchaikovsky worked on was based on the Brothers Grimm 's version of Perrault 's work entitled ' Dornröschen ' . In that version , the
Princess 's parents ( the King and the Queen ) survived the 100 - year sleep to celebrate the Princess 's wedding to the Prince . However , Vsevolozhsky
incorporated Perrault 's other characters from his stories into the ballet , such as Puss in Boots , Little Red Riding Hood , Cinderella , Bluebird , Bluebeard
, Ricky of the Tuft and Tom Thumb . Other French fairy tale characters to be featured are Beauty and the Beast , Pretty Goldilocks and The White Cat .
Regardless , Tchaikovsky was happy to inform the Director of the Imperial Theatre that he had great pleasure studying the work and had come away with adequate
inspiration to do it justice . The choreographer was Marius Petipa , ballet master of the Imperial Ballet , who wrote a very detailed list of instructions as to
the musical requirements .
</item 4>

<item 5>
The Sleeping Beauty (ballet)
The Sleeping Beauty ( ballet ) - wikipedia The Sleeping Beauty ( ballet ) Jump to : navigation , search Ballets by Pyotr Ilyich Tchaikovsky Swan Lake ( 1876 )
Sleeping Beauty ( 1889 ) The Nutcracker ( 1892 ) List of all compositions The Sleeping Beauty ( Russian : Спящая красавица / Spyashchaya krasavitsa ) is a
ballet in a prologue and three acts , first performed in 1890 . The music was composed by Pyotr Ilyich Tchaikovsky ( his opus 66 ) . The score was completed in
1889 , and is the second of his three ballets . The original scenario was conceived by Ivan Vsevolozhsky , and is based on Charles Perrault 's La Belle au bois
dormant . The choreographer of the original production was Marius Petipa . The premiere performance took place at the Mariinsky Theatre in St. Petersburg on
January 15 , 1890 . The work has become one of the classical repertoire 's most famous ballets .
</item 5>

<item 6>
The Sleeping Beauty (ballet)
With subtitles in Esperanto . Solo of Prince Désiré from Pas de deux ( Act 3 ) danced by Rudolf Nureyev ( from YouTube ) Scores ( edit ) Sleeping Beauty :
Scores at the International Music Score Library Project ( IMSLP ) History ( edit ) Tchaikovsky Research Ballets by Pyotr Ilyich Tchaikovsky Swan Lake , Op. 20
Sleeping Beauty , Op. 66 The Nutcracker , Op. 71 List of compositions by Pyotr Ilyich Tchaikovsky The ballets and * revivals of Marius Petipa in Russia 1847 --
59 Paquita ( * 1847 , * 1881 ) Le Diable amoureux ( as `` Satanella '' ) ( * 1848 ) Leda , the Swiss Milkmaid ( 1849 ) Giselle ( * 1850 , * 1884 , * 1899 , *
1903 ) The Star of Granada ( 1855 ) The Rose , the Violet , and the Butterfly ( 1857 ) Le Corsaire ( * 1858 , * 1863 , * 1868 ,
</item 6>

<item 7>
The Sleeping Beauty (ballet)
1968 , London , with the London Festival Ballet at the Royal Festival Hall 1990 , San Francisco , with San Francisco Ballet as choreographed by Helgi Tómasson
in tribute to Tchaikovsky , and with a focus on maintaining the Russian - French connection 1992 , Basel Theater Basel reworked by Youri Vámos with new
narrative involving the life of Anna Anderson and her claim to be Grand Duchess Anastasia . The order of musical numbers has been slightly changed , some
numbers omitted with other music by Tchaikovsky added and major set pieces of Petipa 's choreography retained , but now placed in different narrative context -
often performed as Anderson 's `` memories '' . This version has been performed by a number of central European ballet companies over the past two decades .
</item 7>

<item 8>
The Sleeping Beauty (ballet)
* 1895 ) The Sleeping Beauty ( 1890 ) Nénuphar ( 1890 ) Kalkabrino ( 1891 ) A Fairy Tale ( 1891 ) La Sylphide ( * 1892 ) The Nutcracker ( 1892 ) Cinderella (
1893 ) The Awakening of Flora ( 1894 ) Swan Lake ( * 1895 ) The Little Humpbacked Horse ( as `` The Tsar Maiden '' ) ( * 1895 ) The Calvary Halt ( 1896 ) The
Pearl ( 1896 ) Bluebeard ( 1896 ) Raymonda ( 1898 ) 1900 -- 03 Les Ruses d'Amour or The Trial of Damis ( 1900 ) The Seasons ( 1900 ) Harlequinade ( 1900 ) The
Heart of the Marquis ( 1902 ) The Magic Mirror ( 1903 ) The Romance of the Rosebud and the Butterfly ( never presented ) Pyotr Ilyich Tchaikovsky Operas The
Voyevoda Undina The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa
</item 8>

<item 9>
The Sleeping Beauty (ballet)
19 , as no. 18 was cut in the original production No. 18 Entr'acte symphonique ( solo for violin with light orchestral accompaniment , composed for Leopold Auer
, cut from the original production ) Scene II -- Le château de la belle au bois dormant No. 19 Scène du château de sommeil No. 20 Scène et final -- Le réveil
d'Aurore The Bluebird and Princess Florina ( Valeri Panov and Natalia Makarova ) from the 1964 Russian motion picture featuring artists of the Kirov Ballet .
Act III -- Les Noces de Désiré et d'Aurore No. 21 Marche No. 22 Grand polonaise dansée ( a.k.a. The Procession of the Fairy Tales ) Grand divertissement -- No.
23 Pas de quatre a . Entrée b . Variation de la fée - Or ( transferred by Petipa to Act II as a variation for Carlotta Brianza in the original production ) c .
</item 9>

<item 10>
The Sleeping Beauty (ballet)
Toronto : Dance Collection Danse Educational Publications . p. 31 . Jump up ^ Lawrence & Elizabeth Hanson , Tchaikovsky page 269 Cassell London 1965 Jump up ^
`` US Patent and Trademark Office -- Princess Aurora trademark status '' . Retrieved March 26 , 2010 . Jump up ^ `` An Attempt To Stop The Disney Machine '' .
Retrieved March 26 , 2010 . Deadline Hollywood / Niki Finke , May 1 , 2009 External links ( edit ) Wikimedia Commons has media related to The Sleeping Beauty .
Video samples ( edit ) The Sleeping Beauty - Choreography by Rudolf Nureyev The Ballet Soloist ( aka Russian Ballerina ) -- 1947 Soviet musical film with scenes
from Tchaikovsky 's Swan Lake and The Sleeping Beauty . With subtitles in Esperanto .
</item 10>

<item 11>
The Sleeping Beauty (ballet)
* 1896 ) 1880 -- 99 La Fille du Danube ( * 1880 ) Zoraiya ( 1881 ) La Vivandière ( as `` Markitenka '' ) ( * 1881 ) Pâquerette ( * 1882 ) The Night and the Day
( 1883 ) Pygmalion ( 1883 ) Coppélia ( * 1884 ) Giselle ( * 1884 , 1899 , 1903 ) Le Diable à Quatre ( as `` The Willful Wife '' ) ( * 1885 ) La Fille Mal Gardée
( * 1885 ) The Magic Pills ( 1886 ) The King 's Command ( 1886 , * 1887 , * 1900 ) La Esmeralda ( * 1886 , * 1899 ) The Sacrifices to Cupid ( 1886 ) * Fiametta
( 1887 ) The Vestal ( 1888 ) The Talisman ( 1889 , * 1895 ) The Enchanted Forest ( * 1889 ) The Caprices of a Butterfly ( 1889 , *
</item 11>

<item 12>
The Sleeping Beauty (ballet)
References ( edit ) Jump up ^ Roger Fiske ( 1973 ) : Eulenberg Edition , Foreword to the complete score of the ballet : `` On 2 Feb 1939 Sadler 's Wells
presented the ballet in London with Margot Fonteyn in the title role ... This was the first successful production outside Russia , and it led to The Sleeping
Beauty becoming extremely popular in all countries where classical ballet is cultivated ... The way in which he developed his themes and the lavish originality
with which he scored the music raised his ballets far above those his predecessors had composed . '' Jump up ^ `` The Sleeping Beauty '' . Collections Online .
Royal Opera House . Retrieved 9 April 2016 . Jump up ^ `` Review / Ballet ; San Francisco ' Sleeping Beauty ' Underlines Russian Influences '' . Retrieved
November 27 , 2013 . New York Times / Anna Kisselgoff , March 20 , 1990 ^ Jump up to : Brillarelli , Livia ( 1995 ) . Cecchetti A Ballet Dynasty . Toronto :
Dance Collection Danse Educational Publications . p. 31 .
</item 12>

<item 13>
The Sleeping Beauty (ballet)
* 1891 , * 1903 ) Don Quixote ( 1869 , * 1871 ) Trilby ( 1870 ) Catarina ( * 1870 ) The Two Stars ( 1871 ) La Péri ( * 1872 ) Camargo ( 1872 ) Le Papillon ( *
1874 ) Ondine ( as `` The Naiad and the Fisherman '' ) ( * 1874 , * 1892 ) The Bandits ( 1875 ) The Adventures of Peleus ( 1876 , * 1897 ) A Midsummer Night 's
Dream ( 1876 ) La Bayadère ( 1877 , * 1900 ) Roxana ( 1878 ) Ariadne ( 1878 ) The Daughter of the Snows ( 1879 ) Frizak the Barber ( 1879 ) Mlada ( 1879 ,
</item 13>

<item 14>
Pyotr Ilyich Tchaikovsky’s *The Sleeping Beauty*, his second ballet, was composed in 1888–89 to a scenario by Ivan Vsevolozhsky, based on Charles Perrault’s
fairy tale. Choreographed by Marius Petipa, it premiered at St. Petersburg’s Mariinsky Theatre on January 15, 1890. The Lilac Fairy softens Carabosse’s curse:
Princess Aurora sleeps for a century until Prince Désiré
</item 14>

<item 15>
The Sleeping Beauty (ballet)
2 in C ♯ minor Grand Piano Sonata in G major Portrayals Tchaikovsky ( 1969 film ) Music competitions International Tchaikovsky Competition International
Tchaikovsky Competition for Young Musicians Related articles Antonina Miliukova Belyayev circle Death Modest Ilyich Tchaikovsky Musical style Nadezhda von Meck
Pyotr Ilyich Tchaikovsky in popular media Symphonies by Pyotr Ilyich Tchaikovsky Tchaikovsky State House - Museum The Five Vladimir Davydov Book : Pyotr Ilyich
Tchaikovsky List of compositions by Pyotr Ilyich Tchaikovsky Category : Pyotr Ilyich Tchaikovsky `` Sleeping Beauty '' / `` Little Briar Rose '' by Charles
Perrault and the Brothers Grimm Theatre La Belle au Bois Dormant ( opera ) The Sleeping Beauty ( ballet ) Variants Sun , Moon ,
</item 15>

<item 16>
The Sleeping Beauty (ballet)
The selections in this version are listed as follows : Introduction ( Prologue ) Polacca ( Act 3 ) Pas de Six ( Prologue ) Scene ; Danse des Duchesses ; Danse
des Marquises ( Act 2 ) Farandole ; Danse - Tempo di Mazurka ( Act 2 ) Pas de Quatre ( Act 3 ) Pas de Charactere - Chaperone Rouge et le Loup ( Act 3 ) Pas de
Quatre ( Act 3 ) Coda - les trois Ivans ( Act 3 ) Pas de Deux ( Act 3 ) Finale - Tempo di Mazurka ; Apothéose ( Act 3 ) Trademark controversy ( edit ) The Walt
Disney Company has registered a trademark with the US Patent and Trademark Office , filed 13 March 2007 , for the name `` Princess Aurora '' that covers
production and distribution of motion picture films ; production of television programs ; production of sound and video recordings . Some suggest that this may
limit the ability to perform this ballet , from which Disney acquired some of the music for its animated 1959 film Sleeping Beauty .
</item 16>

<item 17>
The Sleeping Beauty (ballet)
He died in 1893 . By 1903 , The Sleeping Beauty was the second most popular ballet in the repertory of the Imperial Ballet ( the Petipa / Pugni The Pharaoh 's
Daughter was first ) , having been performed 200 times in only 10 years . Original cast members costumed for Act I . At center is Carlotta Brianza as Aurora .
Mariinsky Theatre , St. Petersburg , 1890 A production mounted at the La Scala in Milan did not arouse much interest and it was not until 1921 that , in London
, the ballet finally gained wide acclaim and eventually a permanent place in the classical repertoire . In 1999 , the Mariinsky Ballet reconstructed the
original 1899 production , including reproductions of the original sets and costumes . Although the 1951 Kirov production by Konstantin Sergeyev is available on
DVD / Video , the 1999 `` authentic '' version is only available in short excerpts as of 2007 . The Sleeping Beauty is Tchaikovsky 's longest ballet , lasting
nearly four hours at full length - counting the intermissions .
</item 17>

<item 18>
The Sleeping Beauty (ballet)
The work has become one of the classical repertoire 's most famous ballets . Contents ( hide ) 1 History 1.1 Composition history 1.2 Performance history 2 Roles
and original cast 3 Instrumentation 4 Roles 5 Synopsis 6 Structure 7 Versions by other hands 7.1 Piano arrangements 7.2 Aurora 's Wedding by Sergei Diaghilev 8
Trademark controversy 9 References 10 External links 10.1 Video samples 10.2 Scores 10.3 History History ( edit ) Composition history ( edit ) Tchaikovsky was
approached by the Director of the Imperial Theatres in St. Petersburg , Ivan Vsevolozhsky on 25 May 1888 about a possible ballet adaptation on the subject of
the story of Undine . It was later decided that Charles Perrault 's La Belle au bois dormant would be the story for which Tchaikovsky would compose the music
for the ballet . Tchaikovsky did not hesitate to accept the commission , although he was aware that his only previous ballet , Swan Lake , met with little
enthusiasm at that stage of his career .
</item 18>

<item 19>
The Sleeping Beauty (ballet)
Tchaikovsky worked quickly on the new work at Frolovskoye ; he began initial sketches in the winter of 1888 and began orchestration on the work on 30 May 1889 .
The ballet 's focus was undeniably on the two main conflicting forces of good ( the Lilac Fairy ) and evil ( Carabosse ) ; each has a leitmotif representing
them , which run through the entire ballet , serving as an important thread to the underlying plot . Act III of the work , however , takes a complete break from
the two motifs and instead places focus on the individual characters of the various court dances . Performance history ( edit ) St. Petersburg premiere ( world
premiere ) Date : 15 January 1890 Place : Imperial Mariinsky Theatre , St.
</item 19>

<item 20>
The Sleeping Beauty (ballet)
The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa ( or Mazeppa ) Cherevichki The Enchantress The Queen of Spades Iolanta Ballets Swan Lake
The Sleeping Beauty The Nutcracker Symphonies No. 1 in G minor ( `` Winter Daydreams '' ) No. 2 in C minor ( `` Little Russian '' ) No. 3 in D major ( `` Polish
'' ) No. 4 in F minor Symphony in B minor ( `` Manfred '' ) No. 5 in E minor No. 6 in B minor ( `` Pathétique '' ) No. 7 in E ♭ major ( unfinished ) Concertante
Piano Concerto No. 1 in B ♭ minor Piano Concerto No. 2 in G major Piano Concerto No.
</item 20>
=== END ITEM id=f63707bf9e198314 ===

=== ITEM id=bb5ddf87a8777f05 ===
Gold sentences and facts:
Sentence 0: `` The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit . In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
  Fact 0.0: The Glory of Love is a song.
  Fact 0.1: The Glory of Love was written by Billy Hill.
  Fact 0.2: The Glory of Love was recorded by Benny Goodman in 1936.
  Fact 0.3: Benny Goodman's version of The Glory of Love was a number one pop hit.
  Fact 0.4: In 1951, the R&B vocal group The Five Keys had their biggest R&B hit with their version of The Glory of Love.
  Fact 0.5: The Five Keys' version hit number one on the R&B chart for four non-consecutive weeks.
  Fact 0.6: The Five Keys' recording reportedly sold a million copies.
  Fact 0.7: Pressed recordings of The Five Keys' version are very rare.
Sentence 1: `` The Glory of Love '' Single by Benny Goodman Released 1936 Format 78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952
  Fact 1.0: The Glory of Love is a single by Benny Goodman.
  Fact 1.1: The Glory of Love was released in 1936.
  Fact 1.2: The Glory of Love has the format 78 rpm vinyl.
  Fact 1.3: The Glory of Love was recorded in 1936.
  Fact 1.4: The Glory of Love has the genre pop.
  Fact 1.5: The songwriter of The Glory of Love is Billy Hill.
  Fact 1.6: The Benny Goodman singles chronology lists The Glory of Love (1936).
  Fact 1.7: The Five Keys singles chronology lists The Glory of Love (1951).
  Fact 1.8: The Five Keys singles chronology lists Yes Sir, That's My Baby (1952).

Retrieved items:
<item 1>
The Glory of Love (song)
In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four
non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
</item 1>

<item 2>
Let My Love Open the Door
Imdb.com. 2017 - 05 - 12 . Retrieved 2018 - 03 - 30 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Pete Townshend Discography Studio
albums Who Came First Rough Mix ( w / Ronnie Lane ) Empty Glass All the Best Cowboys Have Chinese Eyes White City : A Novel The Iron Man : A Musical
Psychoderelict Classic Quadrophenia Meher Baba tribute albums ( w / Ronnie Lane et al . ) Happy Birthday I Am With Love O ' Parvardigar Live albums Deep End
Live !
</item 2>

<item 3>
The Glory of Love (song)
Billboard . Retrieved 2012 - 11 - 22 . Jump up ^ `` Billboard R&B Singles Chart '' . Billboard . Retrieved 2016 - 01 - 27 . Preceded by `` Sixty Minute Man ''
by The Dominoes Billboard Best Selling Retail Rhythm & Blues Records number - one single ( The Five Keys version ) September 22 , 1951 Succeeded by `` Sixty
Minute Man '' by The Dominoes Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Glory_of_Love_(song)&oldid=814898703 '' Categories : 1936 songs
1951 singles Benny Goodman songs Otis Redding songs Songs written by Billy Hill ( songwriter ) Billboard Hot R&B / Hip - Hop Songs number - one singles Paul
McCartney songs Hidden categories : Articles needing additional references from December 2015 All articles needing additional references Music infoboxes with
deprecated parameters Articles with hAudio microformats Talk Contents About Wikipedia Norsk Edit links This page was last edited on 11 December 2017 , at 15 :
51 . About Wikipedia
</item 3>

<item 4>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 4>

<item 5>
The Glory of Love (song)
Although The Five Keys recording sold a reported million copies pressed recordings are very rare . Contents ( hide ) 1 Charts 1.1 Weekly charts 2 Otis Redding
version 3 Charts 3.1 Weekly charts 4 References Charts ( edit ) Weekly charts ( edit ) Chart ( 1951 ) Peak position US Billboard Hot Rhythm & Blues Songs Otis
Redding version ( edit ) `` The Glory of Love '' Single by Otis Redding from the album The Dock of the Bay B - side `` I 'm Coming Home '' Released 1967 Format
7 '' vinyl Recorded December , 1967 Genre Soul , Pop Length 2 : 38 Label Volt S419 Songwriter ( s ) Billy Hill Producer ( s ) Steve Cropper Otis Redding singles
chronology `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 ) `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 )
In 1967 , Otis Redding recorded a cover version for his 1968 album , The Dock of the Bay .
</item 5>

<item 6>
Let My Love Open the Door
Let My Love Open the Door - wikipedia Let My Love Open the Door Jump to : navigation , search `` Let My Love Open the Door '' Single by Pete Townshend from the
album Empty Glass B - side `` Greyhound Girl '' Released June 4 , 1980 ( US ) Format 7 '' Recorded March 1980 Genre Art rock , new wave Length 2 : 44 Label Atco
Records Songwriter ( s ) Pete Townshend Producer ( s ) Pete Townshend ,
</item 6>

<item 7>
The Glory of Love (song)
Redding 's cover became a top 20 hit and reached number nineteen on the Billboard R&B Songs chart and number sixty on the Billboard Hot 100 . Charts ( edit )
Weekly charts ( edit ) Chart ( 1967 ) Peak position US Billboard Hot 100 60 US Billboard Hot Rhythm & Blues Songs 19 References ( edit ) Jump up ^ Whitburn ,
Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record Research . p. 205 . Jump up ^ Propes , Steve ( 1973 ) . Those Oldies But Goodies : A Guide to
50 's Record Collecting . The Macmillan Company , New York . p. 42 . Jump up ^ Whitburn , Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record
Research . p. 486 . Jump up ^ `` allmusic ( ( ( Otis Redding > Awards ) ) ) '' . Billboard . Retrieved 2012 - 11 - 22 .
</item 7>

<item 8>
The Glory of Love (song)
The Glory of Love ( song ) - wikipedia The Glory of Love ( song ) Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2015 ) ( Learn how and
when to remove this template message ) For the song by Peter Cetera , see Glory of Love . `` The Glory of Love '' Single by Benny Goodman Released 1936 Format
78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The
Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952 ``
The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit .
</item 8>

<item 9>
Let My Love Open the Door
Initially , Townshend 's manager despised the track due to it `` not sounding like Townshend , '' and wanted it to be removed from Empty Glass . However , upon
the song 's chart success , his manager called to apologize . Despite the song 's critical and commercial success , Pete Townshend did not consider it one of
his best songs . He told Rolling Stone in an interview that `` Let My Love Open the Door '' was `` just a ditty , '' also claiming that he preferred his minor
US hit `` A Little Is Enough '' from the same album . In 1996 , Townshend released a new version of the song , called `` the E. Cola mix '' , turning the song
into a ballad . This version appeared in different television shows and film soundtracks . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 1980 ) Peak
position Canada RPM 100 5 UK Singles Chart 46 U.S. Billboard Hot 100 9 U.S. Cash Box Top 100 11 Year - end charts ( edit ) Chart ( 1980 ) Rank Canada 35 U.S.
</item 9>

<item 10>
God Save the Queen
Some of these are : The French Marquise de Créquy wrote in her Souvenirs that the words `` Grand Dieu , sauvez le Roi ! '' were indeed composed by Jean -
Baptiste Lully in gratitude for the survival by Louis XIV of an anal fistula operation . ( The surgical knife purpose - made for the occasion is on display in
the Musée d'histoire de la médecine . ) Allegedly , Lully had set words by Marie de Brinon to music , and Créquy claimed that the tune was later plagiarised by
Handel , and so adopted by the British as `` un de leurs air nationaux '' . ( The entire story might have been intended as a joke . ) Translated into Latin
under the title Domine , Salvum Fac Regem , it became the French anthem until 1792 . After the Battle of Culloden , the Hanover dynasty supposedly adopted this
melody as the British anthem . James Oswald was a possible author of the Thesaurus Musicus , so may have played a part in the history of the song , but is not a
strong enough candidate to be cited as the composer of the tune .
</item 10>
=== END ITEM id=bb5ddf87a8777f05 ===

=== ITEM id=e97bdc2e9f7cb5ac ===
Gold sentences and facts:
Sentence 0: Fortnite is set in contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to attack the remainder . Considered by Epic as a cross between Minecraft and Left 4 Dead , Fortnite has up to four players cooperating on various missions on randomly - generated maps to collect resources , build fortifications around defensive objectives that are meant to help fight the storm and protect survivors , and construct weapons and traps to engage in combat with waves of these creatures that attempt to destroy the objectives . Players gain rewards through these missions to improve their hero characters , support teams , and arsenal of weapon and trap schematics to be able to take on more difficult missions . The game is supported through microtransactions to purchase in - game currency that can be used towards these upgrades .
  Fact 0.0: Fortnite is set in contemporary Earth.
  Fact 0.1: A sudden appearance of a worldwide storm causes 98% of the world's population to disappear.
  Fact 0.2: Zombie-like creatures rise to attack the remainder of the population.
  Fact 0.3: Epic considers Fortnite a cross between Minecraft and Left 4 Dead.
  Fact 0.4: Fortnite has up to four players cooperating on various missions.
  Fact 0.5: The missions are on randomly generated maps.
  Fact 0.6: Players collect resources in the missions.
  Fact 0.7: Players build fortifications around defensive objectives.
  Fact 0.8: The fortifications are meant to help fight the storm and protect survivors.
  Fact 0.9: Players construct weapons and traps.
  Fact 0.10: Players engage in combat with waves of zombie-like creatures.
  Fact 0.11: The creatures attempt to destroy the objectives.
  Fact 0.12: Players gain rewards through the missions.
  Fact 0.13: Rewards are used to improve hero characters, support teams, and arsenal of weapon and trap schematics.
  Fact 0.14: The rewards help players take on more difficult missions.
  Fact 0.15: The game is supported through microtransactions.
  Fact 0.16: Microtransactions purchase in-game currency.
  Fact 0.17: In-game currency can be used towards these upgrades.
Sentence 1: Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements , claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ? But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the usual . '' Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy development period was due to `` very good reasons . ''
  Fact 1.0: Fortnite was first revealed at the 2011 Spike Video Game Awards (VGA).
  Fact 1.1: Epic's former design director Cliff Bleszinski introduced a trailer for the game at the 2011 Spike Video Game Awards.
  Fact 1.2: Donald Mustard, creative lead at Epic, said in 2017 that the announcement was three weeks after we came up with the idea, before we even made the game.
  Fact 1.3: Fortnite started out as an internal game jam project.
  Fact 1.4: Fortnite represents a departure from the company's previous work.
  Fact 1.5: Bleszinski said Epic wanted to switch things up a little bit and do something different and fun with Fortnite.
  Fact 1.6: Bleszinski described Fortnite as a world where you explore, you scavenge, you build and ultimately you survive.
  Fact 1.7: In an interview with Engadget, Bleszinski claimed the game would be different from the Gears of War series.
  Fact 1.8: Bleszinski said there are no dudebros in Fortnite.
  Fact 1.9: Bleszinski said Gears has been amazing for the team.
  Fact 1.10: Bleszinski said it is fun to stretch the team's wings and do something a little different from the usual.
  Fact 1.11: Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized they announced this game too soon.
  Fact 1.12: Mike Fischer said the lengthy development period was due to very good reasons.

Retrieved items:
<item 1>
Fortnite
Fortnite - wikipedia Fortnite Jump to : navigation , search For the battle royale version of the game , see Fortnite Battle Royale . Fortnite European box art
Developer ( s ) Epic Games People Can Fly Publisher ( s ) Epic Games Director ( s ) Darren Sugg Artist ( s ) Pete Ellis Composer ( s ) Rom Di Prisco Engine
Unreal Engine 4 Platform ( s ) Microsoft Windows macOS PlayStation 4 Xbox One iOS Release 2018 Genre ( s ) Survival Mode ( s ) Single - player , multiplayer
Fortnite is a co-op sandbox survival game developed by Epic Games and People Can Fly and published by Epic Games . The game was released as a paid - for early
access title for Microsoft Windows , macOS , PlayStation 4 and Xbox One on July 25 , 2017 , with a full free - to - play release expected in 2018 . The retail
versions of the game were published by Gearbox Publishing , while online distribution of the PC versions is handled by Epic 's launcher . Fortnite is set in
contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to
attack the remainder .
</item 1>

<item 2>
Fortnite
To help with this transition , the company brought in Tencent who had several games operating under this model . As part of this agreement , Tencent bought a
significant share of ownership in Epic Games through stock acquisition around June 2012 . The shifting of Epic 's approach through Tencent led to the departure
of some high - level staff later that year , including Bleszinski . Fortnite was seen as the spearhead for Epic 's games - as - a-service model as they
collaborated with Tencent . This caused some road bumps in the development of Fortnite , according to Mustard . Fortnite 's development was also slowed as it
was used as the testing ground for the new features of the Unreal 4 engine . By November 2013 , Epic confirmed that Fortnite would not release that year , nor
offered a target released date , though affirmed the game was still in development by several of its studios . Fortnite was a feature in the May 2014 issue of
Game Informer , revealing that the title would be released as a free - to - play game . By 2014 , Fortnite was at a `` pretty functional prototype '' with most
of the Unreal 4 engine elements smoothed out , according to Mustard .
</item 2>

<item 3>
Fortnite
Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy
development period was due to `` very good reasons . '' As the game was at its very preliminary stages at the VGA reveal , the goal of this reveal was to seek
public interest in the title and potential publishing partners as to decide on the game 's release platforms and timeframe . During the July 2012 San Diego
Comic Con , Epic announced that Fortnite would be an exclusive personal computer title , and the first one to be developed by Epic using their new Unreal 4 game
engine , with a planned release in 2013 . The game 's development was originally started in the Unreal 3 engine , but as they progressed , they had seen the
opportunity to work in several of the new feature sets and scripting language offered by Unreal 4 for Fortnite , while still running on most personal computers
at that time .
</item 3>

<item 4>
Fortnite
Jump up ^ Brown , Fraser ( December 10 , 2014 ) . `` Epic pulls back the curtain ( and flesh ) on Fortnite 's monster design '' . PCGamesN . Archived from the
original on July 30 , 2017 . Retrieved July 29 , 2017 . Jump up ^ Greening , Chris ( October 22 , 2016 ) . `` Game Releases Calendar : 2016 Edition '' . Game
Music Online . Archived from the original on September 30 , 2017 . Retrieved July 16 , 2017 . Jump up ^ McWhertor , Michael ( July 12 , 2012 ) . `` Epic Games '
' Fortnite ' will be the developer 's first Unreal Engine 4 game '' . Polygon . Archived from the original on July 30 , 2017 . Retrieved August 1 , 2017 . Jump
up ^ Makuch , Eddie ( July 12 , 2013 ) . `` Epic : Fortnite is `` Minecraft meets Left 4 Dead '' `` . GameSpot . Archived from the original on March 27 , 2015 .
</item 4>

<item 5>
Fortnite
`` Epic Games ' New Franchise FORTnITE Blends Survival Horror With Tower Defense Strategy '' . Forbes . Archived from the original on September 30 , 2017 .
Retrieved July 24 , 2017 . Jump up ^ Markovech , Sam ( June 8 , 2017 ) . `` Fortnite 's years of delays end with not - free - to - play version coming in July
'' . Ars Technica . Archived from the original on June 8 , 2017 . Retrieved June 8 , 2017 . ^ Jump up to : McWhertor , Michael ( March 26 , 2014 ) . `` What 's
the future of games at Epic Games ? '' . Polygon . Archived from the original on June 27 , 2017 . Retrieved June 9 , 2017 . Jump up ^ Schramm , Mike ( December
11 , 2011 ) . `` Cliff B talks Fortnite : ' There 's no dudebros in it ' '' . Engadget . Archived from the original on October 1 , 2017 .
</item 5>

<item 6>
Fortnite
Engadget . Archived from the original on October 1 , 2017 . Retrieved July 24 , 2017 . Jump up ^ Orland , Kyle ( June 8 , 2015 ) . `` Hands - on : Fortnite is
an overwhelming zombie defense experience '' . Ars Technica . Archived from the original on December 8 , 2017 . Retrieved December 7 , 2017 . Jump up ^ Yin -
Pool , Wesley ( December 12 , 2011 ) . `` Epic reveals Minecraft inspiration for Fortnite '' . Eurogamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ Rigney , Ryan ( July 12 , 2012 ) . `` First Screens : Epic 's Fortnite Is the First Unreal Engine 4 Game '' . Wired .
Archived from the original on December 22 , 2016 . Retrieved November 29 , 2017 . Jump up ^ Hafer , T.J. ( July 12 , 2012 ) .
</item 6>

<item 7>
Fortnite
They further opted for personal computer exclusivity to avoid the difficulty of having to go through console certification , and as they planned to be
constantly monitoring and tweaking the game , acting as a dungeon master , the personal computer approach would allow them to do this without restrictions
normally set by console manfuctures . Bleszinski later clarified that they would not rule out release on other platforms as they developed the title . Fortnite
cosplayers at Gamescom 2017 Fortnite 's development was spread among several of Epic 's satellite studios , and was also co-developed by the Polish studio
People Can Fly , which had worked with Epic previously on earlier games , and had been fully acquired by Epic sometime in 2012 . People Can Fly were briefly
renamed Epic Games Poland in 2013 as to align with Epic 's other studios . By March 2014 , there were about 90 developers working on the game . People Can Fly
later returned to being an independent studio and their own name in 2015 , but continued to help Epic with Fortnite 's development . During Fortnite 's
development , Epic had seen the game industry shifting to games as a service model .
</item 7>

<item 8>
Fortnite
Development History Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a
trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before
we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As
Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing
it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements ,
claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ?
But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the
usual . ''
</item 8>

<item 9>
Fortnite
( July 12 , 2012 ) . `` Fortnite will be a PC exclusive and Epic 's first Unreal Engine 4 game '' . PC Gamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ McGee , Maxwell ( July 13 , 2012 ) . `` Epic 's Cliff Bleszinski and Tanya Jessen Talk Up Fortnite '' . GameSpot .
Archived from the original on February 6 , 2018 . Retrieved November 29 , 2017 . ^ Jump up to : Purchase , Robert ( September 1 , 2012 ) . `` Fortnite detailed
at PAX Prime ; Minecraft meets DayZ '' . Eurogamer . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Sheridan ,
Connor ( November 1 , 2013 ) . `` People Can Fly working on Fortnite , renamed Epic Games Poland '' . GamesRadar . Archived from the original on December 2 ,
2017 .
</item 9>

<item 10>
Fortnite
Fortnite was being developed alongside Paragon , which Epic announced on November 2015 . As Paragon seemed to take Epic 's focus , leaving little news about
Fortnite , CEO Tim Sweeney said in March 2016 that they were still committed to Fortnite once Paragon was launched and established , given that much of the work
on Fortnite would take time to get the right balance for gameplay . `` We figure we should start with one major successful launch and do one at a time .
Fortnite will be next . '' By June 2017 , Epic Games announced that Fortnite was now set for a 2018 release across Windows , macOS , and the PlayStation 4 and
Xbox One consoles . Leading up to this free - to - play release , the game was offered as a paid early access period starting on July 25 , 2017 for all
platforms ; players who pre-ordered Founder 's Packs were granted access to the game on July 21 . The lengthy period since the game 's alpha phases was ascribed
to developing Fortnite as a games - as - a-service model , according to creative lead Donald Mustard .
</item 10>
=== END ITEM id=e97bdc2e9f7cb5ac ===

=== ITEM id=50c4d6a9b5101f4f ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 - 13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
  Fact 0.0: The table lists 17 episodes with first airing on September 13, 1969 and last airing on January 17, 1970.
  Fact 0.1: The table lists 8 episodes with first airing on September 12, 1970 and last airing on October 31, 1970.
  Fact 0.2: The table lists 16 episodes with first airing on September 9, 1978 and last airing on December 23, 1978.

Retrieved items:
<item 1>
List of Scooby-Doo, Where Are You! episodes
`` A Clue for Scooby - Doo '' Ghost of Captain Cutler / Captain Cutler September 27 , 1969 ( 1969 - 09 - 27 ) The kids ' beach party is interrupted by a ghost
in a glowing deep sea - diving suit , who they think is connected with the disappearance of several yachts . The mystery leads the gang to a bay known as `` The
Graveyard of Ships '' where they have a run - in with the ghost . `` Mine Your Own Business '' Miner 49er / Hank October 4 , 1969 ( 1969 - 10 - 04 ) Thanks to
Shaggy reading the map upside down , the sleuths end up in Gold City , an old mining town , haunted by the ghost of a miner from 1849 who is said to wander the
mines looking for the last vein of gold .
</item 1>

<item 2>
List of Scooby-Doo, Where Are You! episodes
This is initially the series finale and the last episode under the Scooby - Doo , Where Are You ! name until September , 1978 . Season 3 ( 1978 ) ( revival ) (
edit ) Note : Only the first nine episodes of the sixteen episode 1978 season of Scooby - Doo , listed below , were broadcast under the Scooby - Doo , Where are
You ! name . The revival series was canceled afterward , and the remaining seven episodes , that were intended for the revival , were instead broadcast during
the Scooby 's All - Stars block , and all sixteen were rerun during this block and later syndicated as part of The Scooby - Doo Show . See List of The Scooby -
Doo Show episodes for the entire season run and The Scooby - Doo Show for proper production credits . No . overall No. in season Title Villain ( s ) Original
air date 26 `` Watch Out ! The Willawaw ! ''
</item 2>

<item 3>
List of Scooby-Doo, Where Are You! episodes
5 5 `` Decoy for a Dognapper '' Indian Witch Doctor and Ghost of Geronimo / Buck Masters October 11 , 1969 ( 1969 - 10 - 11 ) When a series of local dognappings
alarms prize - winning dog trainer Buck Masters , the gang offers to have Scooby - Doo pose as a decoy to catch the dognappers . However , their plan works too
well as Scooby is himself dognapped , leading the gang to discover that the dognappers appear to be under the command of a ghostly Indian witch doctor . 6 6 ``
What the Hex Going On ? '' Ghost of Elias Kingston / Stuart Weatherby October 18 , 1969 ( 1969 - 10 - 18 ) The kids pay a visit to their friend Sharon Weatherby
, whose Uncle Stuart has been cursed by the ghost of the family 's neighbor , Elias Kingston . When Uncle Stuart disappears altogether , Mystery , Inc. ventures
into the abandoned and allegedly haunted Kingston Mansion next door , in search of him and the ghost .
</item 3>

<item 4>
List of Scooby-Doo, Where Are You! episodes
is a Saturday morning cartoon produced by Hanna - Barbera . Contents ( hide ) 1 Series overview 2 Episodes 2.1 Season 1 ( 1969 -- 70 ) 2.2 Season 2 ( 1970 ) 2.3
Season 3 ( 1978 ) ( Revival ) 3 References Series overview ( edit ) Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 -
13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
Episodes ( edit ) Season 1 ( 1969 -- 70 ) ( edit ) No . overall No. in season Title Villain ( s ) Original air date `` What a Night for a Knight '' Black Knight
/ Mr.
</item 4>

<item 5>
The list surveys Scooby-Doo television series from *Scooby-Doo, Where Are You!* (1969–70) through *Be Cool, Scooby-Doo!* (2015–18), including *The New
Scooby-Doo Movies*, *The Scooby-Doo Show*, Scrappy-Doo series, *The 13 Ghosts of Scooby-Doo*, *What’s New, Scooby-Doo?*, and *Mystery Incorporated*. It also
covers package
</item 5>

<item 6>
The Hanna-Barbera cartoon *Scooby-Doo, Where Are You!* aired three seasons: 17 episodes (1969–70), 8 episodes (1970), and a 16-episode revival (1978). Season 2
begins with “Nowhere to Hyde” (September 12, 1970): the gang investigates the Ghost of Mr. Hyde, who haunts Dr. Jekyll’s home; Jekyll fears he is transforming,
and housekeeper Helga
</item 6>

<item 7>
List of Scooby-Doo, Where Are You! episodes
episodes ( 1969 -- 1970 ) The New Scooby - Doo Movies episodes ( 1972 -- 73 ) The Scooby - Doo Show episodes ( 1976 -- 78 ) Scooby - Doo and Scrappy - Doo (
1979 -- 1980 ) Scooby - Doo and Scrappy - Doo ( 1980 -- 82 ) The New Scooby and Scrappy - Doo Show / The New Scooby - Doo Mysteries ( 1983 -- 84 ) The 13 Ghosts
of Scooby - Doo ( 1985 ) A Pup Named Scooby - Doo episodes ( 1988 -- 1991 ) What 's New , Scooby - Doo ? episodes ( 2002 -- 06 ) Shaggy & Scooby - Doo Get a
Clue ! episodes ( 2006 -- 08 ) Scooby - Doo ! Mystery Incorporated episodes ( 2010 -- 13 ) Be Cool , Scooby - Doo !
</item 7>

<item 8>
List of Scooby-Doo, Where Are You! episodes
Shaggy later finds a coin inside his pocket from the exhibit , and when the gang go back to return it , they find the mummy has come to life and turned the
professors to stone , and now he wants Shaggy 's coin . 13 13 `` Which Witch is Which ? '' Witch / Zeb Perkins , Zombie / Zeke Perkins December 6 , 1969 ( 1969
- 12 - 06 ) While lost in a swamp , the gang comes across a zombie who spooks them . In the nearby town of Swamp 's End , they learn that a witch nearby brought
the zombie to life , and the gang investigates . 14 14 `` Spooky Space Kook '' Space Kook / Henry Bascombe December 13 , 1969 ( 1969 - 12 - 13 ) The Mystery
Machine runs out of gas in front of a farmhouse , next to an abandoned airfield , which is haunted by a UFO and its ghostly alien driver . 15 15 `` Go Away
Ghost Ship '' Ghost of Redbeard / C.L.
</item 8>

<item 9>
The 1978 revival was canceled after only its first nine episodes aired as *Scooby-Doo, Where Are You!*; the remaining seven aired in *Scooby’s All-Stars*, and
all 16 were later rerun or syndicated as *The Scooby-Doo Show*. Episodes 33–37 featured the Jaguaro in Brazil (Oct. 28), a cat creature tied to Daphne’s aunt
(Nov. 4), a mantis creature at
</item 9>

<item 10>
List of Scooby-Doo, Where Are You! episodes
The only way to claim the inheritance is for Scooby , and the other four heirs to stay the night in the Colonel 's mansion -- which they quickly learn is
haunted by two phantom shadows . Note : In `` Scoobynatural , '' a season 13 episode of The CW horror fantasy show Supernatural , protagonists Sam and Dean
Winchester along with the angel Castiel get sucked into this episode of Scooby - Doo by an actual ghost where they team up with the Scooby Gang to solve the
mystery . 17 17 `` That 's Snow Ghost '' Snow Ghost / Mr. Greenway January 17 , 1970 ( 1970 - 01 - 17 ) While on a skiing vacation at Wolf 's End Lodge , the
kids are scared by the ghost of a Yeti , called the Snow Ghost , who is believed to turn anyone he captures into ghosts . In search of clues , the gang
eventually meet a Tibetan hermit who thinks he is responsible for summoning the monster . Season 2 ( 1970 ) ( edit ) No . overall No.
</item 10>

<item 11>
The page lists episodes of *Scooby-Doo, Where Are You!*, a Saturday-morning cartoon produced by Hanna-Barbera, but the excerpt gives no episode details. It
carries a warning that sources are lacking. The page also links to related Scooby-Doo games, rides, comics, soundtracks, and other media; it was last edited
April 7, 2018.
</item 11>

<item 12>
List of Scooby-Doo, Where Are You! episodes
banner , as the revival series was cancelled . 35 10 `` The Creepy Creature of Vulture 's Claw '' Mantis Creature / Professor Greer November 11 , 1978 ( 1978 -
11 - 11 ) The gang discovers a humanoid mantis creature roaming around Vulture 's Claw Botanical Gardens . 36 11 `` The Diabolical Disc Demon '' The Phantom /
Ace Decade November 18 , 1978 ( 1978 - 11 - 18 ) The kids discovers the Diabolical Disc Demon . He wants a half - finished song of a missing writer and will
stop at nothing to get it . 37 12 `` Scooby 's Chinese Fortune Kooky Caper '' Moon Monster / Uncle Chin November 25 , 1978 ( 1978 - 11 - 25 ) The gang runs into
The Moon Monster . There are rumors that if you run into his shadow , you will be turned into stone .
</item 12>

<item 13>
The excerpts survey *Scooby-Doo* episodes from 1969–70 and the 1978 revival, summarizing mysteries involving ghosts, monsters, witches, robots, mummies, and
criminals across locations such as haunted castles, carnivals, Hawaii, Scotland, and the Bermuda Triangle. They note the 1978 revival’s broadcast and
syndication history, identify the original series’ three-season episode counts, and mention the franchise’s later television series, films, specials, games,
</item 13>

<item 14>
List of Scooby-Doo, Where Are You! episodes
21 `` Scooby 's Night with a Frozen Fright '' Caveman / Professor Wayne Seven Days a Week October 3 , 1970 ( 1970 - 10 - 03 ) While out fishing , Shaggy and
Scooby - Doo hook a two - million - year - old caveman frozen in a block of ice , which the gang learns was lost at sea during a violent storm . They take the
caveman to the Oceanland aquarium , but when someone melts the ice block and the caveman goes on the rampage , the gang decides to stick around and investigate
. 22 5 `` Haunted House Hang - Up '' Headless Spectre / Penrod Stillwall , Phantom / Asa Shanks Love the World October 10 , 1970 ( 1970 - 10 - 10 ) The Mystery
Machine overheats in front of an old spooky mansion , and the gang goes to look for help , but finds out that the house is being haunted by the Headless Spectre
, a terrifying phantom with no head . The mystery gets even stranger when they begin to hear knocking sounds and clues leading to a treasure .
</item 14>

<item 15>
List of Scooby-Doo, Where Are You! episodes
in Arabian Nights ( 1994 ) Scooby - Doo : Behind the Scenes ( 1998 ) Night of the Living Doo ( 2001 ) Scooby - Doo ! Spooky Games ( 2012 ) Scooby - Doo !
Haunted Holidays ( 2012 ) Scooby - Doo ! and the Spooky Scarecrow ( 2013 ) Scooby - Doo ! Mecha Mutt Menace ( 2013 ) Scooby - Doo ! Ghastly Goals ( 2014 )
Scooby - Doo ! and the Beach Beastie ( 2015 ) Lego Scooby - Doo ! Knight Time Terror ( 2015 ) Direct - to - video films Scooby - Doo on Zombie Island ( 1998 )
Scooby - Doo ! and the Witch 's Ghost ( 1999 ) Scooby - Doo and the Alien Invaders ( 2000 ) Scooby - Doo and the Cyber Chase ( 2001 ) Scooby - Doo ! and the
Legend of the Vampire ( 2003 ) Scooby - Doo !
</item 15>

<item 16>
List of Scooby-Doo, Where Are You! episodes
( 2015 -- 18 ) Package shows and programming blocks The Scooby - Doo / Dynomutt Hour ( 1976 -- 77 ) Scooby 's All - Star Laff - A-Lympics / Scooby 's All -
Stars ( 1977 -- 78 ) The Richie Rich / Scooby - Doo Show ( 1980 -- 81 ) The Scooby & Scrappy - Doo / Puppy Hour ( 1982 ) Scary Scooby Funnies ( 1984 -- 85 )
Scooby 's Mystery Funhouse ( 1985 -- 86 ) Television films and specials Hanna - Barbera 's All - Star Comedy Ice Revue ( 1978 ) Scooby Goes Hollywood ( 1979 )
Scooby - Doo Meets the Boo Brothers ( 1987 ) Scooby - Doo and the Ghoul School ( 1988 ) Scooby - Doo ! and the Reluctant Werewolf ( 1988 ) Hanna - Barbera 's
50th : A Yabba Dabba Doo Celebration ( 1989 ) Scooby - Doo !
</item 16>

<item 17>
The episodes include “Never Ape an Ape Man” (Oct. 25, 1969), where the gang’s movie set is terrorized by an ape man; “Foul Play in Funland” (Nov. 1, 1969),
about a runaway robot at an apparently self-running carnival; and a partial entry for “The Backstage Rage,” featuring the Phantom Puppeteer. In “Scooby’s Night
with a Frozen Fright” (Oct. 3
</item 17>

<item 18>
List of Scooby-Doo, Where Are You! episodes
Blowout Beach Bash ( 2017 ) Scooby - Doo ! & Batman : The Brave and the Bold ( 2018 ) Live - action films Scooby - Doo ( 2002 ) 2 : Monsters Unleashed ( 2004 )
The Mystery Begins ( 2009 ) Curse of the Lake Monster ( 2010 ) Daphne & Velma ( 2018 ) Video games Scooby - Doo ( 1986 ) Mystery ( 1995 ) Mystery of the Fun
Park Phantom ( 1999 ) Mystery Adventures ( 2000 ) Classic Creep Capers ( 2000 ) The Cyber Chase ( 2001 ) Night of 100 Frights ( 2002 ) Mystery Mayhem ( 2004 )
Unmasked ( 2005 ) Who 's Watching Who ?
</item 18>

<item 19>
List of Scooby-Doo, Where Are You! episodes
Wickles September 13 , 1969 ( 1969 - 09 - 13 ) While walking home from the movies , Shaggy and Scooby - Doo discover a black suit of armor in a pickup truck ,
and the gang deliver it to the local museum . The kids later break into the museum to search for clues , after learning that the archaeologist who was
transporting the suit is missing , and they find that the knight 's armor has come to life . `` Hassle in the Castle '' Phantom of Vasquez / Bluestone the Great
September 20 , 1969 ( 1969 - 09 - 20 ) The gang goes out on a boating expedition , but gets lost in a fog and crashes their boat on the mysterious Haunted Isle
. They decide to venture to the abandoned Vázquez Castle on the island for help , but instead encounter a transparent phantom running loose , who threatens them
to leave the island and never return .
</item 19>

<item 20>
Two *Scooby-Doo, Where Are You!* episodes aired in 1969. In “A Clue for Scooby-Doo” (September 27), the gang investigates a glowing deep-sea-diver ghost linked
to disappearing yachts and encounters it at the “Graveyard of Ships.” In “Mine Your Own Business” (October 4), Shaggy misreads a map, leading the gang to Gold
City, where they investigate the ghost of a 1849
</item 20>
=== END ITEM id=50c4d6a9b5101f4f ===
