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

=== ITEM id=a78ae1bb4df26f19 ===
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
The ballet scenario that Tchaikovsky worked on was based on the Brothers Grimm 's version of Perrault 's work entitled ' Dornröschen ' . In that version , the
Princess 's parents ( the King and the Queen ) survived the 100 - year sleep to celebrate the Princess 's wedding to the Prince . However , Vsevolozhsky
incorporated Perrault 's other characters from his stories into the ballet , such as Puss in Boots , Little Red Riding Hood , Cinderella , Bluebird , Bluebeard
, Ricky of the Tuft and Tom Thumb . Other French fairy tale characters to be featured are Beauty and the Beast , Pretty Goldilocks and The White Cat .
Regardless , Tchaikovsky was happy to inform the Director of the Imperial Theatre that he had great pleasure studying the work and had come away with adequate
inspiration to do it justice . The choreographer was Marius Petipa , ballet master of the Imperial Ballet , who wrote a very detailed list of instructions as to
the musical requirements .
</item 1>

<item 2>
The Sleeping Beauty (ballet)
With subtitles in Esperanto . Solo of Prince Désiré from Pas de deux ( Act 3 ) danced by Rudolf Nureyev ( from YouTube ) Scores ( edit ) Sleeping Beauty :
Scores at the International Music Score Library Project ( IMSLP ) History ( edit ) Tchaikovsky Research Ballets by Pyotr Ilyich Tchaikovsky Swan Lake , Op. 20
Sleeping Beauty , Op. 66 The Nutcracker , Op. 71 List of compositions by Pyotr Ilyich Tchaikovsky The ballets and * revivals of Marius Petipa in Russia 1847 --
59 Paquita ( * 1847 , * 1881 ) Le Diable amoureux ( as `` Satanella '' ) ( * 1848 ) Leda , the Swiss Milkmaid ( 1849 ) Giselle ( * 1850 , * 1884 , * 1899 , *
1903 ) The Star of Granada ( 1855 ) The Rose , the Violet , and the Butterfly ( 1857 ) Le Corsaire ( * 1858 , * 1863 , * 1868 ,
</item 2>

<item 3>
The Sleeping Beauty (ballet)
Petersburg Balletmaster : Marius Petipa Conductor : Riccardo Drigo Scene Designers : Henrich Levogt ( Prologue ) , Ivan Andreyev ( Act 1 ) , Mikhail Bocharov (
Acts 1 & 2 ) , Matvey Shishkov ( Act 3 ) Costumes : Ivan Vsevolozhsky Moscow premiere Date : 17 January 1899 Place : Moscow Imperial Bolshoi Theatre
Balletmaster : Aleksandr Gorsky Conductor : Andrey Arends Scene Designers : Anatoliy Geltser , Karl Valts ( Waltz ) Other notable productions 1896 , Milan , La
Scala , staged by Giorgio Saracco , Carlotta Brianza as Aurora 1921 , London , Alhambra Theatre , as The Sleeping Princess , Diaghilev production , staged by
Nikolay Sergeyev , scenes by Léon Bakst 1937 , Philadelphia , staged by Catherine Littlefield 1946 , London , Royal Opera House debut , performed by the Sadler
's Wells Ballet .
</item 3>

<item 4>
Dance
On the other hand , the ballet blanc , developed in the 19th century , allows interludes of rhythmic dance that developed into entirely `` plotless '' ballets
in the 20th century and that allowed fast , rhythmic dance - steps such as those of the petit allegro . A well - known example is The Cygnets ' Dance in act two
of Swan Lake . The ballet developed out of courtly dramatic productions of 16th - and 17th - century France and Italy and for some time dancers performed dances
developed from those familiar from the musical suite , all of which were defined by definite rhythms closely identified with each dance . These appeared as
character dances in the era of romantic nationalism . Ballet reached widespread vogue in the romantic era , accompanied by a larger orchestra and grander
musical conceptions that did not lend themselves easily to rhythmic clarity and by dance that emphasised dramatic mime .
</item 4>

<item 5>
The Sleeping Beauty (ballet)
19 , as no. 18 was cut in the original production No. 18 Entr'acte symphonique ( solo for violin with light orchestral accompaniment , composed for Leopold Auer
, cut from the original production ) Scene II -- Le château de la belle au bois dormant No. 19 Scène du château de sommeil No. 20 Scène et final -- Le réveil
d'Aurore The Bluebird and Princess Florina ( Valeri Panov and Natalia Makarova ) from the 1964 Russian motion picture featuring artists of the Kirov Ballet .
Act III -- Les Noces de Désiré et d'Aurore No. 21 Marche No. 22 Grand polonaise dansée ( a.k.a. The Procession of the Fairy Tales ) Grand divertissement -- No.
23 Pas de quatre a . Entrée b . Variation de la fée - Or ( transferred by Petipa to Act II as a variation for Carlotta Brianza in the original production ) c .
</item 5>

<item 6>
The Sleeping Beauty (ballet)
This version has been performed by a number of central European ballet companies over the past two decades . Roles and original cast ( edit ) Role Mariinsky
1890 Bolshoi 1899 King Florestan Feliks Krzesiński ( Mathilde Kschessinska 's father ) Queen Giuseppina Cecchetti Princess Aurora , the Sleeping Beauty Carlotta
Brianza Lyubov Roslavleva Lilac Fairy Marie Petipa M. Grachevskaya Carabosse Enrico Cecchetti Vasiliy Geltser Prince Désiré Pavel Gerdt Ivan Khlyustin Bluebird
Enrico Cecchetti Princess Florine Varvara Nikitina The ballet 's premiere received more favorable accolades than Swan Lake from the press but Tchaikovsky never
had the luxury of being able to witness his work become an instant success in theatres outside of Russia . He died in 1893 .
</item 6>

<item 7>
The Sleeping Beauty (ballet)
Tchaikovsky worked quickly on the new work at Frolovskoye ; he began initial sketches in the winter of 1888 and began orchestration on the work on 30 May 1889 .
The ballet 's focus was undeniably on the two main conflicting forces of good ( the Lilac Fairy ) and evil ( Carabosse ) ; each has a leitmotif representing
them , which run through the entire ballet , serving as an important thread to the underlying plot . Act III of the work , however , takes a complete break from
the two motifs and instead places focus on the individual characters of the various court dances . Performance history ( edit ) St. Petersburg premiere ( world
premiere ) Date : 15 January 1890 Place : Imperial Mariinsky Theatre , St.
</item 7>

<item 8>
The Sleeping Beauty (ballet)
The work has become one of the classical repertoire 's most famous ballets . Contents ( hide ) 1 History 1.1 Composition history 1.2 Performance history 2 Roles
and original cast 3 Instrumentation 4 Roles 5 Synopsis 6 Structure 7 Versions by other hands 7.1 Piano arrangements 7.2 Aurora 's Wedding by Sergei Diaghilev 8
Trademark controversy 9 References 10 External links 10.1 Video samples 10.2 Scores 10.3 History History ( edit ) Composition history ( edit ) Tchaikovsky was
approached by the Director of the Imperial Theatres in St. Petersburg , Ivan Vsevolozhsky on 25 May 1888 about a possible ballet adaptation on the subject of
the story of Undine . It was later decided that Charles Perrault 's La Belle au bois dormant would be the story for which Tchaikovsky would compose the music
for the ballet . Tchaikovsky did not hesitate to accept the commission , although he was aware that his only previous ballet , Swan Lake , met with little
enthusiasm at that stage of his career .
</item 8>

<item 9>
The Sleeping Beauty (ballet)
Without intermissions ( as it appears on several CD sets ) , it lasts nearly three hours . It is nearly always cut . At the premiere , Tsar Alexander III
summoned Tchaikovsky to the imperial box . The Tsar made the simple remark ' Very nice , ' which seemed to have irritated Tchaikovsky , who had likely expected
a more favorable response . Instrumentation ( edit ) Strings : Violins I , Violins II , Violas , Cellos , Double Basses Woodwinds : Piccolo , 2 Flutes , 2 Oboes
, Cor Anglais , 2 Clarinets ( B ♭ , A ) , 2 Bassoons Brass : 4 Horns ( F ) , 2 Cornets ( B ♭ , A ) , 2 Trumpets ( B ♭ , A ) , 3 Trombones , Tuba Percussion :
Timpani , Triangle , Tambourine , Side Drum , Cymbals , Bass Drum , Tam - tam , Glockenspiel Other : 2 Harps , Piano Roles ( edit ) The Royal Court : King
Florestan XXIV Queen , his wife Princess Aurora , the Sleeping Beauty ,
</item 9>

<item 10>
The Sleeping Beauty (ballet)
The Sleeping Beauty ( ballet ) - wikipedia The Sleeping Beauty ( ballet ) Jump to : navigation , search Ballets by Pyotr Ilyich Tchaikovsky Swan Lake ( 1876 )
Sleeping Beauty ( 1889 ) The Nutcracker ( 1892 ) List of all compositions The Sleeping Beauty ( Russian : Спящая красавица / Spyashchaya krasavitsa ) is a
ballet in a prologue and three acts , first performed in 1890 . The music was composed by Pyotr Ilyich Tchaikovsky ( his opus 66 ) . The score was completed in
1889 , and is the second of his three ballets . The original scenario was conceived by Ivan Vsevolozhsky , and is based on Charles Perrault 's La Belle au bois
dormant . The choreographer of the original production was Marius Petipa . The premiere performance took place at the Mariinsky Theatre in St. Petersburg on
January 15 , 1890 . The work has become one of the classical repertoire 's most famous ballets .
</item 10>

<item 11>
The Sleeping Beauty (ballet)
his wife Princess Aurora , the Sleeping Beauty , their daughter Catalabutte , the master - of - ceremonies Courtiers , maids of honor , pages , lackeys The
Fairies : Candide ( Candor ) Coulante , Fleur de farine ( Flowing , Wheat flour ) Miettes qui tombent ( Falling breadcrumbs ) Canari qui chante ( Singing canary
) Violente ( Force ) The Lilac Fairy Carabosse , the evil fairy The Gold , Silver , Sapphire , and Diamond Fairies The Four Suitors : Prince Chéri Prince
Charmant Prince Fortuné Prince Fleur de Pois The Prince 's Hunting Party : Prince Désiré ( Florimund ) Gallifron , Prince Désiré 's tutor The Prince 's friends
, duchesses , baronesses , countesses , and marchionesses Fairy - Tale Characters : Puss - in - Boots The White Cat Cinderella Prince Charming Princess Florine
Bluebird Little Red Riding Hood The Gray Wolf Hop - o ' - My - Thumb , his brothers ,
</item 11>

<item 12>
The Sleeping Beauty (ballet)
Toronto : Dance Collection Danse Educational Publications . p. 31 . Jump up ^ Lawrence & Elizabeth Hanson , Tchaikovsky page 269 Cassell London 1965 Jump up ^
`` US Patent and Trademark Office -- Princess Aurora trademark status '' . Retrieved March 26 , 2010 . Jump up ^ `` An Attempt To Stop The Disney Machine '' .
Retrieved March 26 , 2010 . Deadline Hollywood / Niki Finke , May 1 , 2009 External links ( edit ) Wikimedia Commons has media related to The Sleeping Beauty .
Video samples ( edit ) The Sleeping Beauty - Choreography by Rudolf Nureyev The Ballet Soloist ( aka Russian Ballerina ) -- 1947 Soviet musical film with scenes
from Tchaikovsky 's Swan Lake and The Sleeping Beauty . With subtitles in Esperanto .
</item 12>

<item 13>
The Sleeping Beauty (ballet)
* 1895 ) The Sleeping Beauty ( 1890 ) Nénuphar ( 1890 ) Kalkabrino ( 1891 ) A Fairy Tale ( 1891 ) La Sylphide ( * 1892 ) The Nutcracker ( 1892 ) Cinderella (
1893 ) The Awakening of Flora ( 1894 ) Swan Lake ( * 1895 ) The Little Humpbacked Horse ( as `` The Tsar Maiden '' ) ( * 1895 ) The Calvary Halt ( 1896 ) The
Pearl ( 1896 ) Bluebeard ( 1896 ) Raymonda ( 1898 ) 1900 -- 03 Les Ruses d'Amour or The Trial of Damis ( 1900 ) The Seasons ( 1900 ) Harlequinade ( 1900 ) The
Heart of the Marquis ( 1902 ) The Magic Mirror ( 1903 ) The Romance of the Rosebud and the Butterfly ( never presented ) Pyotr Ilyich Tchaikovsky Operas The
Voyevoda Undina The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa
</item 13>

<item 14>
The Sleeping Beauty (ballet)
1968 , London , with the London Festival Ballet at the Royal Festival Hall 1990 , San Francisco , with San Francisco Ballet as choreographed by Helgi Tómasson
in tribute to Tchaikovsky , and with a focus on maintaining the Russian - French connection 1992 , Basel Theater Basel reworked by Youri Vámos with new
narrative involving the life of Anna Anderson and her claim to be Grand Duchess Anastasia . The order of musical numbers has been slightly changed , some
numbers omitted with other music by Tchaikovsky added and major set pieces of Petipa 's choreography retained , but now placed in different narrative context -
often performed as Anderson 's `` memories '' . This version has been performed by a number of central European ballet companies over the past two decades .
</item 14>

<item 15>
The Sleeping Beauty (ballet)
* 1896 ) 1880 -- 99 La Fille du Danube ( * 1880 ) Zoraiya ( 1881 ) La Vivandière ( as `` Markitenka '' ) ( * 1881 ) Pâquerette ( * 1882 ) The Night and the Day
( 1883 ) Pygmalion ( 1883 ) Coppélia ( * 1884 ) Giselle ( * 1884 , 1899 , 1903 ) Le Diable à Quatre ( as `` The Willful Wife '' ) ( * 1885 ) La Fille Mal Gardée
( * 1885 ) The Magic Pills ( 1886 ) The King 's Command ( 1886 , * 1887 , * 1900 ) La Esmeralda ( * 1886 , * 1899 ) The Sacrifices to Cupid ( 1886 ) * Fiametta
( 1887 ) The Vestal ( 1888 ) The Talisman ( 1889 , * 1895 ) The Enchanted Forest ( * 1889 ) The Caprices of a Butterfly ( 1889 , *
</item 15>

<item 16>
The Sleeping Beauty (ballet)
* 1891 , * 1903 ) Don Quixote ( 1869 , * 1871 ) Trilby ( 1870 ) Catarina ( * 1870 ) The Two Stars ( 1871 ) La Péri ( * 1872 ) Camargo ( 1872 ) Le Papillon ( *
1874 ) Ondine ( as `` The Naiad and the Fisherman '' ) ( * 1874 , * 1892 ) The Bandits ( 1875 ) The Adventures of Peleus ( 1876 , * 1897 ) A Midsummer Night 's
Dream ( 1876 ) La Bayadère ( 1877 , * 1900 ) Roxana ( 1878 ) Ariadne ( 1878 ) The Daughter of the Snows ( 1879 ) Frizak the Barber ( 1879 ) Mlada ( 1879 ,
</item 16>

<item 17>
The Sleeping Beauty (ballet)
1 in D major String Quartet No. 2 in F major String Quartet No. 3 in E ♭ minor Souvenir d'un lieu cher Piano Trio in A minor String Sextet in D minor ( Souvenir
de Florence ) Piano music Scherzo à la russe Souvenir de Hapsal The Seasons ( Les saisons ) Piano Sonata No.
</item 17>

<item 18>
The Sleeping Beauty (ballet)
2 in C ♯ minor Grand Piano Sonata in G major Portrayals Tchaikovsky ( 1969 film ) Music competitions International Tchaikovsky Competition International
Tchaikovsky Competition for Young Musicians Related articles Antonina Miliukova Belyayev circle Death Modest Ilyich Tchaikovsky Musical style Nadezhda von Meck
Pyotr Ilyich Tchaikovsky in popular media Symphonies by Pyotr Ilyich Tchaikovsky Tchaikovsky State House - Museum The Five Vladimir Davydov Book : Pyotr Ilyich
Tchaikovsky List of compositions by Pyotr Ilyich Tchaikovsky Category : Pyotr Ilyich Tchaikovsky `` Sleeping Beauty '' / `` Little Briar Rose '' by Charles
Perrault and the Brothers Grimm Theatre La Belle au Bois Dormant ( opera ) The Sleeping Beauty ( ballet ) Variants Sun , Moon ,
</item 18>

<item 19>
The Sleeping Beauty (ballet)
The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa ( or Mazeppa ) Cherevichki The Enchantress The Queen of Spades Iolanta Ballets Swan Lake
The Sleeping Beauty The Nutcracker Symphonies No. 1 in G minor ( `` Winter Daydreams '' ) No. 2 in C minor ( `` Little Russian '' ) No. 3 in D major ( `` Polish
'' ) No. 4 in F minor Symphony in B minor ( `` Manfred '' ) No. 5 in E minor No. 6 in B minor ( `` Pathétique '' ) No. 7 in E ♭ major ( unfinished ) Concertante
Piano Concerto No. 1 in B ♭ minor Piano Concerto No. 2 in G major Piano Concerto No.
</item 19>

<item 20>
The Sleeping Beauty (ballet)
He died in 1893 . By 1903 , The Sleeping Beauty was the second most popular ballet in the repertory of the Imperial Ballet ( the Petipa / Pugni The Pharaoh 's
Daughter was first ) , having been performed 200 times in only 10 years . Original cast members costumed for Act I . At center is Carlotta Brianza as Aurora .
Mariinsky Theatre , St. Petersburg , 1890 A production mounted at the La Scala in Milan did not arouse much interest and it was not until 1921 that , in London
, the ballet finally gained wide acclaim and eventually a permanent place in the classical repertoire . In 1999 , the Mariinsky Ballet reconstructed the
original 1899 production , including reproductions of the original sets and costumes . Although the 1951 Kirov production by Konstantin Sergeyev is available on
DVD / Video , the 1999 `` authentic '' version is only available in short excerpts as of 2007 . The Sleeping Beauty is Tchaikovsky 's longest ballet , lasting
nearly four hours at full length - counting the intermissions .
</item 20>
=== END ITEM id=a78ae1bb4df26f19 ===

=== ITEM id=a62e48bf7f345ddd ===
Gold sentences and facts:
Sentence 0: Year Rank Player Team Points 1992 1st Abedi Pele Marseille -- 1993 1st Rashidi Yekini Vitória de Setúbal -- 1994 1st Emmanuel Amunike Sporting CP 48 2nd George Weah Paris Saint - Germain 44 Rashidi Yekini Olympiacos 1995 1st George Weah Milan -- 2nd Emmanuel Amunike Sporting CP -- 3rd Daniel Amokachi Everton -- 1st Nwankwo Kanu Internazionale -- 2nd George Weah Milan -- 3rd Daniel Amokachi Beşiktaş -- 1st Victor Ikpeba Monaco 56 2nd Japhet N'Doram Monaco 40 3rd Taribo West Internazionale 35 1998 1st Mustapha Hadji Deportivo La Coruña 76 2nd Jay - Jay Okocha Paris Saint - Germain 74 3rd Sunday Oliseh Ajax 58 1999 1st Nwankwo Kanu Arsenal 46 2nd Samuel Kuffour Bayern Munich 44 3rd Ibrahima Bakayoko Marseille 42 2000 1st Patrick M'Boma Parma 123 2nd Lauren Mallorca 36 3rd Samuel Eto'o Mallorca 29 1st El Hadji Diouf Lens 93 2nd Samuel Kuffour Bayern Munich 66 3rd Samuel Eto'o Mallorca 34 2002 1st El Hadji Diouf Liverpool 93 2nd Papa Bouba Diop Lens 46 3rd Mido Ajax 42 2003 1st Samuel Eto'o Mallorca -- 2nd Didier Drogba Marseille -- 3rd Jay - Jay Okocha Bolton Wanderers -- 1st Samuel Eto'o Barcelona 116 2nd Didier Drogba Chelsea 90 3rd Jay - Jay Okocha Bolton Wanderers 68 2005 1st Samuel Eto'o Barcelona 108 2nd Didier Drogba Chelsea 106 3rd Michael Essien Chelsea 50 2006 1st Didier Drogba Chelsea 79 2nd Samuel Eto'o Barcelona 76 3rd Michael Essien Chelsea 36 2007 1st Frédéric Kanouté Sevilla -- 2nd Michael Essien Chelsea -- 3rd Didier Drogba Chelsea -- 2008 1st Emmanuel Adebayor Arsenal 74 2nd Mohamed Aboutrika Al - Ahly 53 3rd Michael Essien Chelsea 36 2009 1st Didier Drogba Chelsea 92 2nd Samuel Eto'o Internazionale 69 3rd Michael Essien Chelsea 43 1st Samuel Eto'o Internazionale -- 2nd Asamoah Gyan Sunderland -- 3rd Didier Drogba Chelsea -- 2011 1st Yaya Touré Manchester City -- 2nd Seydou Keita Barcelona -- 3rd André Ayew Marseille -- 2012 1st Yaya Touré Manchester City -- 2nd Didier Drogba Shanghai Shenhua -- 3rd Alex Song Barcelona -- 2013 1st Yaya Touré Manchester City 373 2nd John Obi Mikel Chelsea 265 3rd Didier Drogba Galatasaray 236 2014 1st Yaya Touré Manchester City 175 2nd Pierre - Emerick Aubameyang Borussia Dortmund 120 3rd Vincent Enyeama Lille 105 2015 1st Pierre - Emerick Aubameyang Borussia Dortmund 143 2nd Yaya Touré Manchester City 136 3rd André Ayew Swansea City 112 2016 1st Riyad Mahrez Leicester City 361 2nd Pierre - Emerick Aubameyang Borussia Dortmund 313 3rd Sadio Mané Liverpool 186 2017 1st Mohamed Salah Liverpool 625 2nd Sadio Mané Liverpool 507 3rd Pierre - Emerick Aubameyang Borussia Dortmund 311
  Fact 0.0: In 1992, Abedi Pele of Marseille ranked 1st with no points listed.
  Fact 0.1: In 1993, Rashidi Yekini of Vitória de Setúbal ranked 1st with no points listed.
  Fact 0.2: In 1994, Emmanuel Amunike of Sporting CP ranked 1st with 48 points.
  Fact 0.3: In 1994, George Weah of Paris Saint-Germain ranked 2nd with 44 points.
  Fact 0.4: In 1994, Rashidi Yekini of Olympiacos is listed with no rank shown.
  Fact 0.5: In 1995, George Weah of Milan ranked 1st with no points listed.
  Fact 0.6: In 1995, Emmanuel Amunike of Sporting CP ranked 2nd with no points listed.
  Fact 0.7: In 1995, Daniel Amokachi of Everton ranked 3rd with no points listed.
  Fact 0.8: In an entry with no year label, Nwankwo Kanu of Internazionale ranked 1st with no points listed.
  Fact 0.9: In an entry with no year label, George Weah of Milan ranked 2nd with no points listed.
  Fact 0.10: In an entry with no year label, Daniel Amokachi of Beşiktaş ranked 3rd with no points listed.
  Fact 0.11: In an entry with no year label, Victor Ikpeba of Monaco ranked 1st with 56 points.
  Fact 0.12: In an entry with no year label, Japhet N'Doram of Monaco ranked 2nd with 40 points.
  Fact 0.13: In an entry with no year label, Taribo West of Internazionale ranked 3rd with 35 points.
  Fact 0.14: In 1998, Mustapha Hadji of Deportivo La Coruña ranked 1st with 76 points.
  Fact 0.15: In 1998, Jay-Jay Okocha of Paris Saint-Germain ranked 2nd with 74 points.
  Fact 0.16: In 1998, Sunday Oliseh of Ajax ranked 3rd with 58 points.
  Fact 0.17: In 1999, Nwankwo Kanu of Arsenal ranked 1st with 46 points.
  Fact 0.18: In 1999, Samuel Kuffour of Bayern Munich ranked 2nd with 44 points.
  Fact 0.19: In 1999, Ibrahima Bakayoko of Marseille ranked 3rd with 42 points.
  Fact 0.20: In 2000, Patrick M'Boma of Parma ranked 1st with 123 points.
  Fact 0.21: In 2000, Lauren of Mallorca ranked 2nd with 36 points.
  Fact 0.22: In 2000, Samuel Eto'o of Mallorca ranked 3rd with 29 points.
  Fact 0.23: In an entry with no year label, El Hadji Diouf of Lens ranked 1st with 93 points.
  Fact 0.24: In an entry with no year label, Samuel Kuffour of Bayern Munich ranked 2nd with 66 points.
  Fact 0.25: In an entry with no year label, Samuel Eto'o of Mallorca ranked 3rd with 34 points.
  Fact 0.26: In 2002, El Hadji Diouf of Liverpool ranked 1st with 93 points.
  Fact 0.27: In 2002, Papa Bouba Diop of Lens ranked 2nd with 46 points.
  Fact 0.28: In 2002, Mido of Ajax ranked 3rd with 42 points.
  Fact 0.29: In 2003, Samuel Eto'o of Mallorca ranked 1st with no points listed.
  Fact 0.30: In 2003, Didier Drogba of Marseille ranked 2nd with no points listed.
  Fact 0.31: In 2003, Jay-Jay Okocha of Bolton Wanderers ranked 3rd with no points listed.
  Fact 0.32: In an entry with no year label, Samuel Eto'o of Barcelona ranked 1st with 116 points.
  Fact 0.33: In an entry with no year label, Didier Drogba of Chelsea ranked 2nd with 90 points.
  Fact 0.34: In an entry with no year label, Jay-Jay Okocha of Bolton Wanderers ranked 3rd with 68 points.
  Fact 0.35: In 2005, Samuel Eto'o of Barcelona ranked 1st with 108 points.
  Fact 0.36: In 2005, Didier Drogba of Chelsea ranked 2nd with 106 points.
  Fact 0.37: In 2005, Michael Essien of Chelsea ranked 3rd with 50 points.
  Fact 0.38: In 2006, Didier Drogba of Chelsea ranked 1st with 79 points.
  Fact 0.39: In 2006, Samuel Eto'o of Barcelona ranked 2nd with 76 points.
  Fact 0.40: In 2006, Michael Essien of Chelsea ranked 3rd with 36 points.
  Fact 0.41: In 2007, Frédéric Kanouté of Sevilla ranked 1st with no points listed.
  Fact 0.42: In 2007, Michael Essien of Chelsea ranked 2nd with no points listed.
  Fact 0.43: In 2007, Didier Drogba of Chelsea ranked 3rd with no points listed.
  Fact 0.44: In 2008, Emmanuel Adebayor of Arsenal ranked 1st with 74 points.
  Fact 0.45: In 2008, Mohamed Aboutrika of Al-Ahly ranked 2nd with 53 points.
  Fact 0.46: In 2008, Michael Essien of Chelsea ranked 3rd with 36 points.
  Fact 0.47: In 2009, Didier Drogba of Chelsea ranked 1st with 92 points.
  Fact 0.48: In 2009, Samuel Eto'o of Internazionale ranked 2nd with 69 points.
  Fact 0.49: In 2009, Michael Essien of Chelsea ranked 3rd with 43 points.
  Fact 0.50: In an entry with no year label, Samuel Eto'o of Internazionale ranked 1st with no points listed.
  Fact 0.51: In an entry with no year label, Asamoah Gyan of Sunderland ranked 2nd with no points listed.
  Fact 0.52: In an entry with no year label, Didier Drogba of Chelsea ranked 3rd with no points listed.
  Fact 0.53: In 2011, Yaya Touré of Manchester City ranked 1st with no points listed.
  Fact 0.54: In 2011, Seydou Keita of Barcelona ranked 2nd with no points listed.
  Fact 0.55: In 2011, André Ayew of Marseille ranked 3rd with no points listed.
  Fact 0.56: In 2012, Yaya Touré of Manchester City ranked 1st with no points listed.
  Fact 0.57: In 2012, Didier Drogba of Shanghai Shenhua ranked 2nd with no points listed.
  Fact 0.58: In 2012, Alex Song of Barcelona ranked 3rd with no points listed.
  Fact 0.59: In 2013, Yaya Touré of Manchester City ranked 1st with 373 points.
  Fact 0.60: In 2013, John Obi Mikel of Chelsea ranked 2nd with 265 points.
  Fact 0.61: In 2013, Didier Drogba of Galatasaray ranked 3rd with 236 points.
  Fact 0.62: In 2014, Yaya Touré of Manchester City ranked 1st with 175 points.
  Fact 0.63: In 2014, Pierre-Emerick Aubameyang of Borussia Dortmund ranked 2nd with 120 points.
  Fact 0.64: In 2014, Vincent Enyeama of Lille ranked 3rd with 105 points.
  Fact 0.65: In 2015, Pierre-Emerick Aubameyang of Borussia Dortmund ranked 1st with 143 points.
  Fact 0.66: In 2015, Yaya Touré of Manchester City ranked 2nd with 136 points.
  Fact 0.67: In 2015, André Ayew of Swansea City ranked 3rd with 112 points.
  Fact 0.68: In 2016, Riyad Mahrez of Leicester City ranked 1st with 361 points.
  Fact 0.69: In 2016, Pierre-Emerick Aubameyang of Borussia Dortmund ranked 2nd with 313 points.
  Fact 0.70: In 2016, Sadio Mané of Liverpool ranked 3rd with 186 points.
  Fact 0.71: In 2017, Mohamed Salah of Liverpool ranked 1st with 625 points.
  Fact 0.72: In 2017, Sadio Mané of Liverpool ranked 2nd with 507 points.
  Fact 0.73: In 2017, Pierre-Emerick Aubameyang of Borussia Dortmund ranked 3rd with 311 points.

Retrieved items:
<item 1>
African Footballer of the Year
Rsssf.com. 2001 - 01 - 05 . Retrieved 2014 - 01 - 09 . Jump up ^ `` African Player of the Year '' . rsssf.com. 2000 - 01 - 01 . Retrieved 2013 - 07 - 02 . Jump
up ^ `` African Player of the Year '' . rsssf.com. 2000 - 01 - 01 . Retrieved 2016 - 09 - 29 .
</item 1>

<item 2>
African Footballer of the Year
Club -- -- El Mokawloon -- -- Sunderland -- -- Girondins Bordeaux -- -- FC Mulhouse -- -- Hearts of Oak -- -- FC Sion -- -- Aydınspor -- -- JS Kabylie -- --
Bolton Wanderers -- -- Everton FC -- -- Ajax Amsterdam -- -- Ismaily SC -- -- Zamalek SC -- AS Cannes -- -- Stade Lavallois -- -- Lille OSC -- -- Stade Rennais
-- -- Olympiacos -- -- Horoya AC -- -- PSV Eindhoven -- -- OC Agaza -- -- Beşiktaş -- -- Galatasaray -- -- Swansea City -- -- See also ( edit ) BBC African
Footballer of the Year African Women Footballer of the Year FIFA World Player of the Year CAF Awards References ( edit ) Jump up ^ `` African Player of the Year
1993 '' . Rsssf.com. 2001 - 01 - 05 . Retrieved 2014 - 01 - 09 . Jump up ^ `` African Player of the Year 1994 '' . Rsssf.com. 2001 - 01 - 05 .
</item 2>

<item 3>
African Footballer of the Year
Cannes 52 1992 1st Abedi Pele Marseille 198 2nd George Weah Paris Saint - Germain 161 3rd Tony Yeboah Eintracht Frankfurt 64 1993 1st Abedi Pele Marseille 119
2nd Tony Yeboah Eintracht Frankfurt 117 3rd Rashidi Yekini Vitória de Setúbal 104 1994 1st George Weah Paris Saint - Germain 148 2nd Emmanuel Amunike Sporting
CP 133 3rd Daniel Amokachi Everton 99 CAF award ( 1992 -- present ) ( edit ) Samuel Eto'o won the award four times . Yaya Touré won the award four consecutive
times from 2011 to 2014 . Pierre - Emerick Aubameyang was the first player from Gabon to win the award in 2015 . Mohamed Salah is the latest player to win the
award in 2017 . Year Rank Player Team Points 1992 1st Abedi Pele Marseille -- 1993 1st Rashidi Yekini Vitória de Setúbal -- 1994 1st
</item 3>

<item 4>
African Footballer of the Year
Keïta 1971 : Sunday 1972 : Souleymane 1973 : Bwanga 1974 : Moukila 1975 : Faras 1976 : Milla 1977 : Dhiab 1978 : Abdul Razak 1979 : N'Kono 1980 : Manga -
Onguéné 1981 : Belloumi 1982 : N'Kono 1983 : El Khatib 1984 : Abega 1985 : Timoumi 1986 : Zaki 1987 : Madjer 1988 : Bwalya 1989 : Weah 1990 : Milla 1991 : Abedi
Pele 1992 : Abedi Pele 1993 : Abedi Pele 1994 : Weah CAF award 1992 : Abedi Pele 1993 : Yekini 1994 : Amunike 1995 : Weah 1996 : Kanu 1997 : Ikpeba 1998 : Hadji
1999 : Kanu 2000 : M'Boma 2001 : Diouf 2002 :
</item 4>

<item 5>
African Footballer of the Year
It had already been replaced by an official award given out by the Confederation of African Football since 1992 . Year Rank Player Team Points 1970 1st Salif
Keïta Saint - Étienne 54 2nd Laurent Pokou ASEC Abidjan 28 Ali Abo Greisha Ismaily 1971 1st Ibrahim Sunday Asante Kotoko 29 2nd Robert Mensah Asante Kotoko 15
3rd François Ndoumbé Canon Yaoundé 13 1972 1st Chérif Souleymane Hafia 21 2nd Bwanga Tshimen TP Mazembe 16 3rd Petit Sory Hafia 14 1973 1st Bwanga Tshimen TP
Mazembe 49 2nd Kazadi Mwamba TP Mazembe 44 3rd Laurent Pokou ASEC Abidjan 41 1st Paul Moukila CARA Brazzaville 57 2nd Lobilo Boba Vita Club 32 3rd Hassan
Shehata Zamalek 28 1st Ahmed Faras Mohammédia 28 2nd
</item 5>

<item 6>
African Footballer of the Year
Michael Essien Chelsea 36 2007 1st Frédéric Kanouté Sevilla -- 2nd Michael Essien Chelsea -- 3rd Didier Drogba Chelsea -- 2008 1st Emmanuel Adebayor Arsenal 74
2nd Mohamed Aboutrika Al - Ahly 53 3rd Michael Essien Chelsea 36 2009 1st Didier Drogba Chelsea 92 2nd Samuel Eto'o Internazionale 69 3rd Michael Essien Chelsea
43 1st Samuel Eto'o Internazionale -- 2nd Asamoah Gyan Sunderland -- 3rd Didier Drogba Chelsea -- 2011 1st Yaya Touré Manchester City -- 2nd Seydou Keita
Barcelona -- 3rd André Ayew Marseille -- 2012 1st Yaya Touré Manchester City -- 2nd Didier Drogba Shanghai Shenhua -- 3rd Alex Song Barcelona -- 2013 1st Yaya
Touré Manchester City 373 2nd John Obi Mikel Chelsea 265 3rd Didier Drogba Galatasaray 236 2014
</item 6>

<item 7>
African Footballer of the Year
African Footballer of the Year - wikipedia African Footballer of the Year Jump to : navigation , search The African Footballer of the Year award , presented to
the best African footballer each year , has been conferred by the Confederation of African Football ( CAF ) since 1992 . An earlier African Footballer of the
Year Golden Ball award was given out between 1970 and 1994 by France Football magazine . The changes resulted in parallel Golden Ball awards given out to Abedi
Pele and George Weah in 1993 and 1994 by the magazine although the CAF sponsored awards for those years were won respectively by Rashidi Yekini and Emmanuel
Amuneke , as well as two awards given to Abedi Pelé in 1992 . France Football discontinued the election from 1995 after the European Ballon d'Or -- also awarded
by the magazine -- had been opened to all players in the European leagues . On 2 February 2008 , Sevilla 's Frédéric Kanouté was named the 2007 African
Footballer of the Year .
</item 7>

<item 8>
African Footballer of the Year
Zamalek 28 1st Ahmed Faras Mohammédia 28 2nd Roger Milla Tonnerre Yaoundé 24 Mamadou Aliou Kéïta Hafia 1976 1st Roger Milla Tonnerre Yaoundé 33 2nd Papa Camara
Hafia 32 3rd Ali Bencheikh MC Alger 27 1977 1st Tarak Dhiab Espérance Tunis 45 2nd Papa Camara Hafia 33 3rd Segun Odegbami Shooting Stars 29 1978 1st Karim
Abdul Razak Asante Kotoko 58 2nd Ali Bencheikh MC Alger 33 3rd Thomas N'Kono Canon Yaoundé 29 1979 1st Thomas N'Kono Canon Yaoundé 55 2nd Adolf Armah Hearts of
Oak 23 3rd Kerfalla Bangoura Horoya 15 1980 1st Jean Manga - Onguéné Canon Yaoundé 64 2nd Segun Odegbami Shooting Stars 41 3rd Théophile Abega Canon Yaoundé
</item 8>

<item 9>
African Footballer of the Year
DR Congo -- Gabon Zambia -- Togo -- Tunisia -- -- Congo -- -- Chad -- -- Wins By Club ( edit ) Club Winners Runners - up Third places Olympique Marseille
Manchester City -- Chelsea 6 AS Monaco Barcelona Asante Kotoko -- Canon Yaoundé RCD Mallorca Inter Milan Liverpool Arsenal -- -- Paris SG -- Hafia Conacry TP
Mazembe -- Borussia Dortmund -- Sporting CP -- Al Ahly FC Porto Tonnerre Yaoundé -- RC Lens -- Milan -- Sporting CP -- GC Mascara -- Vitória de Setúbal --
Cercle Brugge -- -- CARA Brazzaville -- -- Leicester City -- -- AS Saint - Étienne -- -- Toulouse FC -- -- Parma -- -- FAR Rabat -- -- SCC Mohammédia -- -- JS
Saint - Pierroise -- -- Deportivo de La Coruña -- -- Espanyol -- -- Sevilla -- -- Espérance ST -- -- Bayern Munich -- -- MC Alger -- ASEC Mimosas -- Montpellier
-- Eintracht Frankfurt -- Shooting Stars -- Shanghai Shenhua -- -- Vita Club -- -- El Mokawloon -- -- Sunderland -- -- Girondins Bordeaux -- -- FC
</item 9>

<item 10>
African Footballer of the Year
Chelsea 265 3rd Didier Drogba Galatasaray 236 2014 1st Yaya Touré Manchester City 175 2nd Pierre - Emerick Aubameyang Borussia Dortmund 120 3rd Vincent Enyeama
Lille 105 2015 1st Pierre - Emerick Aubameyang Borussia Dortmund 143 2nd Yaya Touré Manchester City 136 3rd André Ayew Swansea City 112 2016 1st Riyad Mahrez
Leicester City 361 2nd Pierre - Emerick Aubameyang Borussia Dortmund 313 3rd Sadio Mané Liverpool 186 2017 1st Mohamed Salah Liverpool 625 2nd Sadio Mané
Liverpool 507 3rd Pierre - Emerick Aubameyang Borussia Dortmund 311 Wins By Country ( edit ) Nation Winners Runners - up Third places Cameroon 11 8 11 Ivory
Coast 8 6 7 Ghana 6 7 7 Nigeria 5 6 7 Morocco 0 Algeria 5 Liberia -- Egypt Mali -- Senegal Guinea DR Congo -- Gabon Zambia -- Togo -- Tunisia -- -- Congo -- --
Chad -- -- Wins
</item 10>
=== END ITEM id=a62e48bf7f345ddd ===

=== ITEM id=02bdc3202ecadb86 ===
Gold sentences and facts:
Sentence 0: `` Lord Have Mercy on the Working Man '' is a song written by Kostas and recorded by American country music singer Travis Tritt . It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 .
  Fact 0.0: Lord Have Mercy on the Working Man is a song.
  Fact 0.1: Kostas wrote the song Lord Have Mercy on the Working Man.
  Fact 0.2: Travis Tritt, an American country music singer, recorded the song Lord Have Mercy on the Working Man.
  Fact 0.3: Lord Have Mercy on the Working Man was released in August 1992.
  Fact 0.4: Lord Have Mercy on the Working Man was the first of five singles from Travis Tritt's third studio album T-R-O-U-B-L-E.
  Fact 0.5: Lord Have Mercy on the Working Man became Travis Tritt's tenth entry on the Billboard Hot Country Singles & Tracks charts.
  Fact 0.6: The Billboard Hot Country Singles & Tracks chart is now called Hot Country Songs.
  Fact 0.7: Lord Have Mercy on the Working Man peaked at number 5 on the Billboard chart.
Sentence 1: `` Lord Have Mercy on the Working Man '' Single by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology `` Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' ( 1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 )
  Fact 1.0: Lord Have Mercy on the Working Man is a single by Travis Tritt from the album T-R-O-U-B-L-E.
  Fact 1.1: The B-side of the single is Lord Have Mercy on the Working Man (album version).
  Fact 1.2: The single was released on August 10, 1992.
  Fact 1.3: The single format is CD single.
  Fact 1.4: The genre of the single is country.
  Fact 1.5: The album version of the song has a length of 4:55.
  Fact 1.6: The label of the single is Warner Bros. Nashville.
  Fact 1.7: Kostas is the songwriter of Lord Have Mercy on the Working Man.
  Fact 1.8: Gregg Brown is the producer of Lord Have Mercy on the Working Man.
  Fact 1.9: The Travis Tritt singles chronology lists Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).
  Fact 1.10: The Travis Tritt singles chronology then repeats Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).

Retrieved items:
<item 1>
Lord Have Mercy on the Working Man
Lord Have Mercy on the Working Man - wikipedia Lord Have Mercy on the Working Man Jump to : navigation , search `` Lord Have Mercy on the Working Man '' Single
by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single
Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology ``
Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' (
1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Lord Have Mercy on the Working Man '' is a song
written by Kostas and recorded by American country music singer Travis Tritt .
</item 1>

<item 2>
God Save the Queen
Bid strife and hatred cease Bid hope and joy increase Spread universal peace God save us all ! Historic alternative verses ( edit ) Around 1745 , anti-Jacobite
sentiment was captured in a verse appended to the song , with a prayer for the success of Field Marshal George Wade 's army then assembling at Newcastle . These
words attained some short - term use , although they did not appear in the published version in the October 1745 Gentleman 's Magazine . This verse was first
documented as an occasional addition to the original anthem by Richard Clark in 1822 , and was also mentioned in a later article on the song , published by the
Gentleman 's Magazine in October 1836 . Therein , it is presented as an `` additional verse ... though being of temporary application only ... stored in the
memory of an old friend ... who was born in the very year 1745 , and was thus the associate of those who heard it first sung '' , the lyrics given being : Lord
, grant that Marshal Wade , May by thy mighty aid , Victory bring . May he sedition hush , and like a torrent rush , Rebellious Scots to crush , God save the
King .
</item 2>

<item 3>
Lord Have Mercy on the Working Man
( 1995 ) . Country Music Culture : From Hard Times to Heaven . Univ . Press of Mississippi . p. 233 . ISBN 0 - 87805 - 722 - 6 . Retrieved 28 August 2009 . Jump
up ^ `` Top RPM Country Tracks : Issue 1864 . '' RPM . Library and Archives Canada . November 28 , 1992 . Retrieved August 15 , 2013 . Jump up ^ `` Travis Tritt
Chart History ( Hot Country Songs ) '' . Billboard . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Travis Tritt singles Country Club ``
Country Club '' `` Help Me Hold On '' `` I 'm Gonna Be Somebody '' `` Put Some Drive in Your Country '' `` Drift Off to Dream '' It 's All About to Change ``
Here 's a Quarter ( Call Someone Who Cares ) '' `` Anymore '' `` The Whiskey Ai n't Workin ' '' ( With Marty Stuart ) `` Nothing Short of Dying '' T-R-O-U-B-L-E
`` Lord Have Mercy on the Working Man '' ``
</item 3>

<item 4>
Sacrifice (song)
The lyrics are by Bernie Taupin and the music by John . The song appears on the 1989 album Sleeping with the Past . It was first released in October 1989 , then
in 1990 , and was the second single from the album . It achieved success , particularly in France and the UK , where it became his first solo chart - topper ,
spending five weeks at the top . A country music cover of the song was performed by Don Henley and Vince Gill as part of the 2018 tribute album Restoration :
Reimagining the Songs of Elton John and Bernie Taupin . Contents ( hide ) 1 Overview 1.1 Background and writing 1.2 Music video 1.3 Chart performance 2 Track
listings 3 Charts and sales 3.1 Weekly charts 3.2 Year - end charts 3.3 Certifications and sales 4 Personnel 5 References 6 External links Overview ( edit )
Background and writing ( edit ) `` Sacrifice '' is inspired both by the Aretha Franklin song `` Do Right Woman , Do Right Man '' and described as a Percy Sledge
song by Elton John .
</item 4>

<item 5>
Lord Have Mercy on the Working Man
Music video ( edit ) Jack Cole directed the song 's music video . In the book Country Music Culture : From Hard Times to Heaven , Curtis W. Ellison wrote that
the song 's music video `` confronted a litany of personal oppressions attributed to government policy '' that coincided with Bill Clinton 's presidential
campaign . Chart performance ( edit ) `` Lord Have Mercy on the Working Man '' spent 20 weeks on the Billboard Hot Country Singles & Tracks ( now Hot Country
Songs ) charts in 1992 , peaking at number 5 . The song also reached number 10 on the Canadian RPM Country Tracks charts . Chart ( 1992 ) Peak position Canada
Country Tracks ( RPM ) 10 US Hot Country Songs ( Billboard ) 5 References ( edit ) ^ Jump up to : T-R-O-U-B-L-E ( cassette insert ) . Travis Tritt . Warner
Bros. Records . 1992 . 45048 . Jump up ^ Hurst , Jack ( 13 August 1992 ) . `` Satellite show Travis Tritt to launch new album from Park West '' . Chicago
Tribune . Retrieved 28 August 2009 .
</item 5>

<item 6>
God Save the Queen
Dr Henry Carey : Scholes refutes this attribution : first on the grounds that Carey himself never made such a claim ; second , when the claim was made by Carey
's son ( in 1795 ) , it was in support of a request for a pension from the British Government ; and third , the younger Carey claimed that his father , who died
in 1743 , had written parts of the song in 1745 . It has also been claimed that the work was first publicly performed by Carey during a dinner in 1740 in honour
of Admiral Edward `` Grog '' Vernon , who had captured the Spanish harbour of Porto Bello ( then in Gran Colombia , now in Panamá ) during the War of Jenkins '
Ear . Scholes recommends the attribution `` traditional '' or `` traditional ; earliest known version by John Bull ( 1562 -- 1628 ) '' . The English Hymnal (
musical editor Ralph Vaughan Williams ) gives no attribution , stating merely `` 17th or 18th cent . '' Original lyrics ( edit ) God save great George our king
God save our noble king , God save the king !
</item 6>

<item 7>
Lord Have Mercy on the Working Man
Ai n't Country '' My Honky Tonk History `` The Girl 's Gone Wild '' `` What Say You '' ( with John Mellencamp ) `` I See Me '' The Storm `` You Never Take Me
Dancing '' `` Something Stronger Than Me '' The Calm After ... `` Sometimes Love Just Ai n't Enough '' ( With Tyler Reese ) Other songs `` This One 's Gonna
Hurt You ( For a Long , Long Time ) '' ( with Marty Stuart ) `` Take It Easy '' `` The Devil Comes Back to Georgia '' ( With Mark O'Connor , Charlie Daniels ,
Johnny Cash , and Marty Stuart ) `` Honky Tonkin 's What I Do Best '' ( With Marty Stuart ) `` Hope '' `` Here 's Your Sign ( Get the Picture ) '' ( With Bill
Engvall ) `` Same Old Train '' `` Out of Control Raging Fire '' ( with Patty Loveless ) `` Southern Boy '' ( with Charlie Daniels ) `` Bible Belt '' ( with
Little Feat ) `` Move It On Over '' `` Lonesome , On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
Graph query row:
song: Lord Have Mercy on the Working Man
relationship: CREATED
songwriter: Kostas
</item 8>

<item 9>
God Save the Queen
The first music proper , a performance of the National Anthem was programmed by Christopher Strachey on the Mark II Manchester Electronic Computer at same venue
, in 1951 . Later that year , short extracts of three pieces , the first being the National Anthem , were recorded there by a BBC outside broadcasting unit :
the other pieces being `` Ba Ba Black Sheep , and `` In the Mood '' . Researchers at the University of Canterbury , Christchurch restored the acetate master
disc in 2016 and the results may be heard on Soundcloud . Reception ( edit ) The philosopher and reformer Jeremy Bentham praised `` God Save the King '' in 1796
: `` the melody recommending itself by beauty to the most polished ears , and by its simplicity to the rudest ear . A song of this complexion , implanted by the
habit of half a century in the mass of popular sentiment , can not be refused a place in the inventory of the national blessings . '' Ludwig van Beethoven wrote
`` I have to show the English a little of what a blessing ' God Save the King ' is '' . Alex Marshall , the British author of Republic or Death !
</item 9>

<item 10>
God Save the Queen
p. 203 . Jump up ^ White , Richard Grant ( 1861 ) . National Hymns : How They are Written and how They are Not Written . Rudd & Carleton . p. 42 . Jump up ^
Dana , Charles Anderson ( 1882 ) . Household Book of Poetry . p. 384 . Jump up ^ Hymns Ancient and Modern , Revised Version . SCM - Canterbury Press Ltd. 1982 .
p. 504 . ISBN 0 - 907547 - 06 - 0 . Jump up ^ Baden - Powell , Robert ( 1908 ) . Scouting for Boys . p. 341 . Jump up ^ Official versions published by Kneller
Hall Royal Military School of Music Jump up ^ Jeffrey Richards ( 2002 ) . Imperialism And Music : Britain 1876 - 1953 . Manchester University Press . p. 120 .
ISBN 0719045061 . Jump up ^ Richards p. 91 Jump up ^ Dearmer , Percy ; Vaughan Williams , Ralph ( 1925 ) . Songs of Praise .
</item 10>

<item 11>
Lord Have Mercy on the Working Man
On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lord_Have_Mercy_on_the_Working_Man&oldid=789364103 '' Categories : 1992 singles
Travis Tritt songs Songs written by Kostas ( songwriter ) Warner Bros. Records singles 1992 songs Hidden categories : Articles with hAudio microformats
Singlechart usages for Canadacountry Singlechart called without artist Singlechart called without song Singlechart usages for Billboardcountrysongs Talk
Contents About Wikipedia Add links This page was last edited on 6 July 2017 , at 22 : 41 . Text is available under the Creative Commons Attribution - ShareAlike
License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the
Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 11>

<item 12>
What a Friend We Have in Jesus
The tune was in the labor protest movement due to its wide popularity . `` Dump the Bosses Off Your Backs '' ( words by John Brill ) was published in the IWW ``
Little Red Songbook '' and has been recorded by dozens of artists including Utah Phillips , Anne Feeney , and Joe Glazer . A Norwegian version was used in the
film Trollhunter . Published versions ( edit ) Rise Up Singing , page 98 The Lutheran Hymnal , hymn # 457 References ( edit ) Wikisource has original text
related to this article : What a Friend We Have in Jesus Jump up ^ `` What a Friend We Have in Jesus '' . Retrieved 2007 - 05 - 03 . Jump up ^ Polack , W.G. (
1941 ) . Handbook to the Lutheran Hymnal . St. Louis : Concordia . p. 323 . Jump up ^ `` Washington Phillips discography '' . wirz.de . Retrieved August 24 ,
2015 . Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic .
</item 12>

<item 13>
God Save the Queen
Not in this land alone , But be God 's mercies known From shore to shore : Lord make the nations see That men should brothers be , And form one family The wide
world o'er Official peace version ( edit ) A less militaristic version of the song , titled `` Official peace version , 1919 '' , was first published in the
hymn book Songs of Praise in 1925 . This was `` official '' in the sense that it was approved by the British Privy Council in 1919 . However , despite being
reproduced in some other hymn books , it is largely unknown today . God save our gracious Queen ! Long live our noble Queen ! God save The Queen ! Send her
victorious Happy and glorious Long to reign over us God save the Queen ! One realm of races four Blest more and ever more God save our land ! Home of the brave
and free Set in the silver sea True nurse of chivalry God save our land ! Of many a race and birth From utmost ends of earth God save us all ! Bid strife and
hatred cease Bid hope and joy increase Spread universal peace God save us all !
</item 13>

<item 14>
Lord Have Mercy on the Working Man
Dying '' T-R-O-U-B-L-E `` Lord Have Mercy on the Working Man '' `` Can I Trust You with My Heart '' `` T-R-O-U-B-L-E '' `` Looking Out for Number One '' ``
Worth Every Mile '' Ten Feet Tall and Bulletproof `` Foolish Pride '' `` Ten Feet Tall and Bulletproof '' `` Between an Old Memory and Me '' `` Tell Me I Was
Dreaming '' Greatest Hits : From the Beginning `` Sometimes She Forgets '' `` Only You ( And You Alone ) '' The Restless Kind `` More Than You 'll Ever Know ''
`` Where Corn Do n't Grow '' `` She 's Going Home with Me '' `` Helping Me Get Over You '' ( With Lari White ) `` Still in Love with You '' No More Looking over
My Shoulder `` If I Lost You '' `` No More Looking Over My Shoulder '' `` Start the Car '' Down the Road I Go `` Best of Intentions '' `` It 's a Great Day to
Be Alive '' `` Love of a Woman '' `` Modern Day Bonnie and Clyde '' Strong Enough `` Strong Enough to Be Your Man '' `` Country Ai n't Country '' My Honky Tonk
History `` The Girl 's Gone Wild '' ``
</item 14>

<item 15>
Lord Have Mercy on the Working Man
Chicago Tribune . Retrieved 28 August 2009 . ^ Jump up to : Whitburn , Joel ( 2006 ) . The Billboard Book of Top 40 Country Hits ( 2 ed . ) . Billboard Books .
p. 353 . ISBN 0 - 8230 - 8291 - 1 . Jump up ^ Walker , Teresa M. ( 4 September 1992 ) . `` Travis Tritt 's rockin ' country '' . Gainesville Sun . Archived from
the original on 12 July 2012 . Retrieved 28 August 2009 . Jump up ^ Larsen , Dave ( 18 September 1992 ) . `` Recordings on review '' . Dayton Daily News .
Retrieved 28 August 2009 . Jump up ^ Nash , Alanna ( 4 September 1992 ) . `` T-R-O-U-B-L-E in mind '' . Entertainment Weekly . Retrieved 28 August 2009 . Jump
up ^ Billboard , August 15 , 1992 Jump up ^ Ellison , Curtis W.
</item 15>

<item 16>
Lord Have Mercy on the Working Man
It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard
Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 . Contents ( hide ) 1 Content 2 Critical reception 3 Music video 4
Chart performance 5 References 6 External links Content ( edit ) `` Lord Have Mercy on the Working Man '' is a moderate up - tempo whose lyrics centralize on a
theme of economic injustice towards blue collar workers . The instrumentation features various forms of percussion from Sam Bacco , including crotales , wobble
board , spoons and a broom . Richard Bennett and Wendell Cox play guitar solos before the third verse , and Brooks & Dunn , T. Graham Brown , George Jones ,
Little Texas , Dana McVicker , Tanya Tucker and Porter Wagoner all sing background vocals on the final chorus .
</item 16>

<item 17>
God Save the Queen
Carl Maria von Weber uses the `` God Save the King '' theme at the end of his `` Jubel Overture '' Giuseppe Verdi included `` God Save the Queen '' in his ``
Inno delle nazioni '' ( Hymn of the Nations ) , composed for the London 1862 International Exhibition . Benjamin Britten arranged `` God Save the Queen '' in
1961 for the Leeds Festival . This version has been programmed several times at the Last Night of the Proms . Charles Ives wrote Variations on `` America '' for
organ in 1891 at age seventeen . It included a polytonal section in three simultaneous keys , though this was omitted from performances at his father 's request
, because `` it made the boys laugh out loud '' . Ives was fond of the rapid pedal line in the final variation , which he said was `` almost as much fun as
playing baseball '' . The piece was not published until 1949 ; the final version includes an introduction , seven variations and a polytonal interlude . The
piece was adapted for orchestra in 1963 by William Schuman .
</item 17>

<item 18>
Lord Have Mercy on the Working Man
Critical reception ( edit ) Teresa M. Walker , in her review for the Gainesville Sun , said that with the assistance from superstars on the final chorus , the
song `` should shoot up the charts . '' Dave Larsen of the Dayton Daily News cited it as one of the stronger tracks on the album , saying that the album ``
works best when Tritt sticks with the populist approach . '' Alanna Nash of Entertainment Weekly said of the song , `` Tritt finds a solid image for his laborer
's lament ( ... ) But the melody is so slight that he resorts to an acoustic arrangement that evokes Jimmie Rodgers and the young Roy Acuff . '' Deborah Evans
Price , of Billboard magazine gave the song a mixed review , saying that while the final chorus of song features famous country artists , it was too bad that
the entire song is n't as strong as the last verse . Music video ( edit ) Jack Cole directed the song 's music video .
</item 18>

<item 19>
God Save the Queen
Some of these are : The French Marquise de Créquy wrote in her Souvenirs that the words `` Grand Dieu , sauvez le Roi ! '' were indeed composed by Jean -
Baptiste Lully in gratitude for the survival by Louis XIV of an anal fistula operation . ( The surgical knife purpose - made for the occasion is on display in
the Musée d'histoire de la médecine . ) Allegedly , Lully had set words by Marie de Brinon to music , and Créquy claimed that the tune was later plagiarised by
Handel , and so adopted by the British as `` un de leurs air nationaux '' . ( The entire story might have been intended as a joke . ) Translated into Latin
under the title Domine , Salvum Fac Regem , it became the French anthem until 1792 . After the Battle of Culloden , the Hanover dynasty supposedly adopted this
melody as the British anthem . James Oswald was a possible author of the Thesaurus Musicus , so may have played a part in the history of the song , but is not a
strong enough candidate to be cited as the composer of the tune .
</item 19>

<item 20>
God Save the Queen
He also points to several pieces by Henry Purcell , one of which includes the opening notes of the modern tune , setting the words `` God Save the King '' .
Nineteenth - century scholars and commentators mention the widespread belief that an old Scots carol , `` Remember O Thou Man '' was the source of the tune .
The first published version of what is almost the present tune appeared in 1744 in Thesaurus Musicus . The 1744 version of the song was popularised in Scotland
and England the following year , with the landing of Charles Edward Stuart and was published in The Gentleman 's Magazine ( see illustration above ) . This
manuscript has the tune depart from that which is used today at several points , one as early as the first bar , but is otherwise clearly a strong relative of
the contemporary anthem . It was recorded as being sung in London theatres in 1745 , with , for example , Thomas Arne writing a setting of the tune for the
Drury Lane Theatre . Scholes ' analysis includes mention of `` untenable '' and `` doubtful '' claims , as well as `` an American misattribution '' .
</item 20>
=== END ITEM id=02bdc3202ecadb86 ===

=== ITEM id=75fead0166d9a747 ===
Gold sentences and facts:
Sentence 0:  It was driven by Eddie Irvine, who was in his second year with the team, and Luciano Burti, who had deputised for Irvine at the 2000 Austrian Grand Prix.
  Fact 0.0: The car described in this sentence was driven by Eddie Irvine.
  Fact 0.1: Eddie Irvine was in his second year with the team.
  Fact 0.2: The car described in this sentence was also driven by Luciano Burti.
  Fact 0.3: Luciano Burti had deputised for Eddie Irvine at the 2000 Austrian Grand Prix.
Sentence 1: Edmund Irvine Jr. (born 10 November 1965) is a retired British racing driver from Northern Ireland.
  Fact 1.0: Edmund Irvine Jr. was born on 10 November 1965.
  Fact 1.1: Edmund Irvine Jr. is a retired British racing driver.
  Fact 1.2: Edmund Irvine Jr. is from Northern Ireland.

Retrieved items:
<item 1>
1999 British Grand Prix
The 1999 British Grand Prix was a Formula One motor race held on 11 July 1999 at the Silverstone Circuit near Silverstone, England.

 It was the eighth race of the 1999 Formula One season.

 The 60-lap race was won by McLaren driver David Coulthard after he started from third position.

 Eddie Irvine finished second for the Ferrari team and Williams driver Ralf Schumacher came in third.
</item 1>

<item 2>
Lee–Lin rivalry
Nevertheless, the pair are good friends off court, having invited one another to each other's wedding and sharing a mutual love for fast cars and watches.

 Among the cars that Lee owns include a crystal grey Bentley Continental GT, a white Audi R8, a white Ferrari F430, a grey Nissan Skyline GTR, Range Rover
Evoque, yellow Lamborghini Aventador and a BMW X6 besides the cars given to him by national automaker Proton.

 Lin, on the other hand, has a Porsche Panamera, a grey Aston Martin DBS and also a black Nissan Skyline GTR among his vast collection of supercars.
</item 2>

<item 3>
1983 Volvo International – Doubles
Sherwood Stewart and Ferdi Taygan were the defending champions but they competed with different partners that year, Stewart with Mark Edmondson and Taygan with
Cássio Motta.
</item 3>

<item 4>
Jordan 194
The Jordan 194 was a Formula One car for the 1994 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 Kelvin Burt was named as test driver, but his mileage in the car was limited.

 The engine was a Hart 1035 3.5 V10, a developed version of the engine which had proved promising in 1993.

 The team's main sponsor was Sasol, with additional financial support coming from Arisco, the Irish government and other smaller sponsors.

 With driver aids such as traction control and active suspension banned for the 1994 season, the car used a conventional semi-automatic gearbox and pushrod
double wishbone suspension.

 The simpler technical regulations of 1994 seemed to benefit Jordan and the 194 recaptured the level of performance seen in the team's debut season, 1991.

 Indeed, the cut-down airbox and drooping front wing of the 194 recalled the design features of the 1991 car.
</item 4>

<item 5>
Spyker F8-VII
The Spyker F8-VII (subsequently known as the Force India VJM01) was a Formula One car, constructed by Spyker F1 that competed in the 2007 Formula One World
Championship.

 A "B Specification" car named the Spyker F8-VIIB was launched at the Italian Grand Prix and used for the remainder of the 2007 season.

 The engine of Spyker F8-VII car was Ferrari 056 despite the team opted for 2006-spec engine due to cost reasons.

 For the 2008 World Championship, Force India used a slightly modified version of the F8-VIIB, called the Force India VJM01 named after team owners Vijay
Mallya, Jan Mol and Michiel Mol.

 The VJM01 used 2007-spec Ferrari 056 engines instead of 2008-spec.

 The F8-VII was the only car constructed by Spyker F1 in their own right after their take-over from the struggling Midland F1 team part way through 2006.
</item 5>

<item 6>
Jaguar R2
The Jaguar R2 was the car with which the Jaguar team competed in the Formula One season.

 It was driven by Eddie Irvine, who was in his second year with the team, and Luciano Burti, who had deputised for Irvine at the 2000 Austrian Grand Prix.

 However, the Brazilian was replaced by Pedro de la Rosa after only four Grands Prix.
</item 6>

<item 7>
1999 Japanese Grand Prix
The 1999 Japanese Grand Prix (formally the XXV Fuji Television Japanese Grand Prix) was a Formula One motor race held on 31 October 1999 at the Suzuka
International Racing Course in Suzuka, Japan.

 It was the sixteenth and final round of the 1999 Formula One season.

 The 53-lap race was won by McLaren driver Mika Häkkinen after starting from second position.

 Michael Schumacher finished second in a Ferrari with team-mate Eddie Irvine finishing third.

 Häkkinen's victory confirmed him as 1999 Drivers' Champion.

 Ferrari were also confirmed as Constructors' Champions.
</item 7>

<item 8>
Eddie Irvine
Edmund Irvine Jr. (born 10 November 1965) is a retired British racing driver from Northern Ireland.

 He was a Formula One driver between 1993 and 2002, and runner-up in the 1999 World Drivers' Championship, driving for Scuderia Ferrari.
</item 8>

<item 9>
Spyker F1
The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World
Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.

 The change to the Spyker name was accompanied by a switch in racing livery from the red and white previously used by Midland, to an orange and silver
scheme—already seen on the Spyker Spyder GT2-R—orange being the national colour and the auto racing colour of the Netherlands.

 At the end of the 2007 season the team was sold and renamed Force India.
</item 9>

<item 10>
Orlando Brown (actor)
Orlando Brown (born December 4, 1987) is an American actor, voice actor, rapper and singer.

 He is best known for his role as Eddie Thomas in "That's So Raven", 3J Winslow in "Family Matters", Tiger in "Major Payne", Max in "Two of a Kind", Damey Wayne
in the short-lived Waynehead, Dobbs in "Max Keeble's Big Move", and Frankie in "Eddie's Million Dollar Cook Off".
</item 10>

<item 11>
2005 Chinese Grand Prix
The 2005 Chinese Grand Prix was the final Formula One motor race of the 2005 Formula One season which took place on 16 October 2005 at the Shanghai
International Circuit.

 This was the second Chinese Grand Prix to be held since the event's 2004 inception.

 The race was won by the new World Champion, Renault's Fernando Alonso.

 McLaren driver Kimi Räikkönen was four seconds behind in second position, a reflection of their season long duel for the championship.

 Toyota driver Ralf Schumacher was third.

 Renault won the Constructors' Championship at this race; they had led McLaren by two points before the start of the race.

 This was the final race for Antônio Pizzonia, the Minardi and Jordan teams, although both teams continued into 2006 under different names (Scuderia Toro Rosso
and Midland F1 Racing respectively).

 This was also last win for a car equipped with a 6-speed gearbox and with a V10 engine.
</item 11>

<item 12>
1997 Japanese Grand Prix
The 1997 Japanese Grand Prix (officially known as the XXIII Fuji Television Japanese Grand Prix) was a Formula One motor race held on 12 October 1997 at the
Suzuka Circuit, Suzuka.

 It was the 16th and penultimate race of the 1997 Formula One season.

 The 53-lap race was won by Michael Schumacher for the Ferrari team after starting from second position.

 Heinz-Harald Frentzen finished second in a Williams, and Eddie Irvine third in the other Ferrari.

 Irvine led much of the race before moving over to assist Schumacher's championship battle by blocking Drivers' Championship leader Jacques Villeneuve.
</item 12>

<item 13>
1988 Volvo International – Doubles
Jorge Lozano and Todd Witsken won in the final 6–3, 7–6 against Pieter Aldrich and Danie Visser.
</item 13>

<item 14>
1997 Argentine Grand Prix
The 1997 Argentine Grand Prix was a Formula One motor race held at Autódromo Oscar Alfredo Gálvez in Buenos Aires, Argentina on 13 April 1997.

 It was the third race of the 1997 Formula One season and the 600th World Championship event.

 The 72-lap race was won by Williams driver Jacques Villeneuve after he started from pole position.

 Eddie Irvine finished second for the Ferrari team and Jordan driver Ralf Schumacher came in third.
</item 14>

<item 15>
Midland F1 Racing
Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.

 It competed in the 2006 Formula One season with drivers Christijan Albers and Tiago Monteiro.

 The team was created by the renaming of Jordan Grand Prix after its purchase by Canadian businessman, and owner of the Midland Group, Alex Shnaider.

 The team was registered as the first Russian Formula One team, reflecting Shnaider's roots, although it continued to be based in the United Kingdom, at
Jordan's Silverstone factory.

 Towards the end of the 2006 season, the team was sold to Spyker Cars N.V.; the team raced in its last three Grands Prix under the official name "Spyker MF1
Racing".

 In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
</item 15>

<item 16>
Tom Trana
Tom Trana (29 November 1937, in Kristinehamn, Sweden – May 17, 1991), was a famous motor rally driver.

 This Värmland sportsman was Volvo's counterpart to Saab's Erik Carlsson ("Carlsson på taket" - "Carlsson on the roof").

 It has been said that he had to drive the rear-wheel drive Volvo more enthusiastically than Carlsson, with the front-wheel drive Saab.
</item 16>

<item 17>
2001 Monaco Grand Prix
The 2001 Monaco Grand Prix (formally the LIX Grand Prix de Monaco) was a Formula One motor race held at the Circuit de Monaco on 27 May 2001.

 It was the seventh race of the 2001 Formula One season.

 The 78-lap race was won by Michael Schumacher driving for the Ferrari team.

 Rubens Barrichello finished second in the other Ferrari with Eddie Irvine third for the Jaguar team.

 Schumacher's win was his fourth of season, and Irvine's third place was the first podium position for the Jaguar team.
</item 17>

<item 18>
E. J. Carroll
Edward John Carroll (1874-1931), better known as E.J. Carroll, was an Australian theatre and film entrepreneur.

 He produced several films of Snowy Baker and Raymond Longford and helped establish Birch, Carroll and Coyle.

 Difficulties in securing international distribution for his films turned him away from production towards exhibition.
</item 18>

<item 19>
Jaguar R3
The Jaguar R3 is a Formula One racing car with which Jaguar Racing competed in the 2002 Formula One season.

 The car was launched on January 4, 2002.

 It was driven by Eddie Irvine and Pedro de la Rosa, both retained from 2001.
</item 19>

<item 20>
Jordan 195
The Jordan 195 was a Formula One car for the 1995 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 The team never employed a test driver.

 The engine was a Peugeot A10 3.0 V10.

 The team's main sponsor was Total.
</item 20>
=== END ITEM id=75fead0166d9a747 ===
