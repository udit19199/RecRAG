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

=== ITEM id=5200b710aa9701a4 ===
Gold sentences and facts:
Sentence 0: Pravda (Russian: Правда ; ] , "Truth") is a Russian broadsheet newspaper, formerly the official newspaper of the Communist Party of the Soviet Union, when it was one of the most influential papers in the country with a circulation of 11 million.
  Fact 0.0: Pravda's Russian name is Правда, which means 'Truth'.
  Fact 0.1: Pravda is a Russian broadsheet newspaper.
  Fact 0.2: Pravda was formerly the official newspaper of the Communist Party of the Soviet Union.
  Fact 0.3: When Pravda was the official newspaper of the Communist Party of the Soviet Union, it was one of the most influential papers in the country.
  Fact 0.4: When Pravda was one of the most influential papers in the country, its circulation was 11 million.
Sentence 1: Stiffelio is an opera in three acts by Giuseppe Verdi, from an Italian libretto by Francesco Maria Piave.
  Fact 1.0: Stiffelio is an opera.
  Fact 1.1: Stiffelio is an opera in three acts.
  Fact 1.2: Stiffelio is by Giuseppe Verdi.
  Fact 1.3: Stiffelio uses an Italian libretto by Francesco Maria Piave.

Retrieved items:
<item 1>
Pagliacci
Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.

 It is the only Leoncavallo opera that is still widely performed.

 Opera companies have frequently staged "Pagliacci" with "Cavalleria rusticana" by Mascagni, a double bill known colloquially as 'Cav and Pag'.
</item 1>

<item 2>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 2>

<item 3>
Stiffelio
Stiffelio is an opera in three acts by Giuseppe Verdi, from an Italian libretto by Francesco Maria Piave.

 The origin of this was the novel “Le pasteur d’hommes”, by Émile Souvestre, which was published in 1838.

 This was adapted into the French play "Le pasteur, ou L'évangile et le foyer" by Émile Souvestre and Eugène Bourgeois.

 That was in turn translated into Italian by Gaetano Vestri as "Stifellius"; this formed the basis of Piave's libretto.
</item 3>

<item 4>
Giuseppe Verdi
Giuseppe Fortunino Francesco Verdi (] ; 9 or 10 October 1813 – 27 January 1901) was an Italian opera composer.
</item 4>

<item 5>
L'Orfeo discography
The 1969 recording by Nicholas Harnoncourt and the Vienna Concentus Musicus, using Harnoncourt's edition based on period instruments, was praised for "making
Monteverdi's music sound something like the way he imagined".

 In 1981 Siegfried Heinrich, with the Early Music Studio of the Hesse Chamber Orchestra, recorded a version which re-created the original Striggio libretto
ending, adding music from Monteverdi's 1616 ballet "Tirsi e Clori" for the Bacchante scenes.

 Among more recent recordings, that of Emmanuelle Haïm has been praised for its dramatic effect.

 The 21st century has seen the issue of an increasing number of recordings on DVD.
</item 5>

<item 6>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 6>

<item 7>
Bernhard Bötel’s roles ranged from Mozart’s Belmonte to Verdi’s Duke of Mantua. The entries survey operas across eras: Gluck’s reform works *Orfeo ed Euridice*
(1762) and *Paride ed Elena* (1770); Hasse’s *Romolo ed Ersilia* (1765); Rossini’s *Mosè in Egitto* (1818); and later works by Donizetti, Bernstein,
</item 7>

<item 8>
Orfeo ed Euridice
Orfeo ed Euridice (French version: Orphée et Eurydice ; English: "Orpheus and Eurydice") is an opera composed by Christoph Willibald Gluck based on the myth of
Orpheus, set to a libretto by Ranieri de' Calzabigi.

 It belongs to the genre of the "azione teatrale", meaning an opera on a mythological subject with choruses and dancing.

 The piece was first performed at the Burgtheater in Vienna on 5 October 1762 in the presence of Empress Maria Theresa.

 "Orfeo ed Euridice" is the first of Gluck's "reform" operas, in which he attempted to replace the abstruse plots and overly complex music of "opera seria" with
a "noble simplicity" in both the music and the drama.
</item 8>

<item 9>
Il trittico
Il trittico ("The Triptych") is the title of a collection of three one-act operas, "Il tabarro", "Suor Angelica", and "Gianni Schicchi", by Giacomo Puccini.

 The work received its world premiere at the Metropolitan Opera on 14 December 1918.
</item 9>

<item 10>
The entries span opera, music, theatre, literature and Renaissance history. Bernhard Bötel sang roles from Mozart to Verdi; operas range from Gluck and Hasse to
Rossini and later composers. Commedia dell’arte’s masked stock characters, improvisation and lazzi are described. Musical highlights include Tchaikovsky’s
Second Piano Concerto, Debussy’s *Masques* and Bartók’s quartets. Other topics include Verdi’s Busseto theatre,
</item 10>

<item 11>
Daphne (opera)
Daphne, Op.

82, is an opera in one act by Richard Strauss, subtitled "Bucolic Tragedy in One Act".

 The German libretto was by Joseph Gregor.

 The opera is based loosely on the mythological figure Daphne from Ovid's "Metamorphoses" and includes elements taken from "The Bacchae" by Euripides.

 The opera premiered at the Semperoper in Dresden on 15 October 1938, originally intended as a double bill with Strauss' "Friedenstag", but as the scale of
"Daphne" grew, that idea was abandoned.

 The conductor of the first performance was Karl Böhm, to whom the opera was dedicated.
</item 11>

<item 12>
The material surveys Italian opera history and related figures. Verdi’s Busseto theatre opened in 1868, seats 300, and occupies the former Pallavicino fortress.
Verdi studied under Ferdinando Provesi from age 11; French composer Ambroise Thomas wrote *Mignon* and *Hamlet*, whose 1868 premiere featured bass Armand
Castelmary, later famed for dying onstage in New York. Monteverdi, a Renaissance-to-Baroque pioneer,
</item 12>

<item 13>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 13>

<item 14>
Romolo ed Ersilia (Hasse)
Romolo ed Ersilia is an opera in three acts composed by Johann Adolph Hasse to an Italian-language libretto by Pietro Metastasio.

 The opera was commissioned by Empress Maria Theresa to celebrate the marriage of her son Leopold to Maria Luisa of Spain.

 The opera was first performed on 6 August 1765, the day after their wedding, in the court theatre of the Imperial Palace in Innsbruck.

 The opera received its first performance in modern times in 2011 during the Innsbruck Festival of Early Music.
</item 14>

<item 15>
Operalia, The World Opera Competition
Operalia, The World Opera Competition is an annual international competition for young opera singers.

 Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti,
Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
</item 15>

<item 16>
Paride ed Elena
Paride ed Elena (] ; "Paris and Helen") is an opera by Christoph Willibald Gluck.

 It is the third of Gluck's so-called reform operas for Vienna, following "Alceste" and "Orfeo ed Euridice", and the least often performed of the three.

 Like its predecessors, the libretto was written by Ranieri de' Calzabigi.

 The opera tells the story of the events between the Judgment of Paris and the flight of Paris and Helen to Troy.

 It was premiered at the Burgtheater in Vienna on 3 November 1770.
</item 16>

<item 17>
Lucrezia Borgia (opera)
Lucrezia Borgia is a melodramatic opera in a prologue and two acts by Gaetano Donizetti.

 Felice Romani wrote the Italian libretto after the play "Lucrezia Borgia" by Victor Hugo, in its turn after the legend of Lucrezia Borgia.

 "Lucrezia Borgia" was first performed on 26 December 1833 at La Scala, Milan.
</item 17>

<item 18>
Barbara Frittoli
Barbara Frittoli (born 19 April 1967) is an Italian operatic soprano who has sung leading roles in opera houses throughout Europe and in the United States.

 She was born in Milan and graduated from the Milan Conservatory.

 She made her Metropolitan Opera debut in 1995 as Micaela in "Carmen" and has gone on to sing in over 80 performances there including Donna Elvira in "Don
Giovanni", Fiordiligi in "Così fan tutte", Angelica in "Suor Angelica", Desdemona in "Otello", the title role in "Luisa Miller", Amelia in "Simon Boccanegra",
Vitellia in "La clemenza di Tito" and Alicia Ford in "Falstaff".
</item 18>

<item 19>
Suor Angelica
Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.

 It is the second opera of the trio of operas known as "Il trittico" ("Triptych").

 It received its world premiere at the Metropolitan Opera on December 14, 1918.
</item 19>

<item 20>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 20>
=== END ITEM id=5200b710aa9701a4 ===

=== ITEM id=789c2c8ccae14a33 ===
Gold sentences and facts:
Sentence 0: Sleepless in Seattle is a 1993 American romantic comedy-drama film directed and co-written by Nora Ephron, based on a story by Jeff Arch.
  Fact 0.0: Sleepless in Seattle is a 1993 film.
  Fact 0.1: Sleepless in Seattle is an American film.
  Fact 0.2: Sleepless in Seattle is a romantic comedy-drama film.
  Fact 0.3: Sleepless in Seattle was directed by Nora Ephron.
  Fact 0.4: Sleepless in Seattle was co-written by Nora Ephron.
  Fact 0.5: Sleepless in Seattle is based on a story by Jeff Arch.
Sentence 1:  It stars Tom Hanks and Meg Ryan, alongside a supporting cast featuring Bill Pullman, Ross Malinger, Rob Reiner, Rosie O'Donnell, Gaby Hoffmann, Victor Garber, and Rita Wilson.
  Fact 1.0: Sleepless in Seattle stars Tom Hanks.
  Fact 1.1: Sleepless in Seattle stars Meg Ryan.
  Fact 1.2: Sleepless in Seattle has a supporting cast featuring Bill Pullman.
  Fact 1.3: Sleepless in Seattle has a supporting cast featuring Ross Malinger.
  Fact 1.4: Sleepless in Seattle has a supporting cast featuring Rob Reiner.
  Fact 1.5: Sleepless in Seattle has a supporting cast featuring Rosie O'Donnell.
  Fact 1.6: Sleepless in Seattle has a supporting cast featuring Gaby Hoffmann.
  Fact 1.7: Sleepless in Seattle has a supporting cast featuring Victor Garber.
  Fact 1.8: Sleepless in Seattle has a supporting cast featuring Rita Wilson.
Sentence 2: Roseann O'Donnell (born March 21, 1962) is an American comedian, actress, author, and television personality.
  Fact 2.0: Roseann O'Donnell was born on March 21, 1962.
  Fact 2.1: Roseann O'Donnell is an American comedian.
  Fact 2.2: Roseann O'Donnell is an American actress.
  Fact 2.3: Roseann O'Donnell is an American author.
  Fact 2.4: Roseann O'Donnell is an American television personality.

Retrieved items:
<item 1>
Sexual Life
Sexual Life is a 2005 comedy-drama, independent film written and directed by Ken Kwapis, who would go on to chronicle modern romantic life in the better-known
"He's Just Not That Into You" in 2009.

 Produced by Ken Aguado and distributed by Showtime Independent Films.

 Cast members include Azura Skye, Carla Gallo, Anne Heche, Elizabeth Banks, Tom Everett Scott, and Steven Weber.
</item 1>

<item 2>
Reese Witherspoon (born 1976) is an American actress, producer, and entrepreneur who began as a child performer. Her films include *The Man in the Moon*,
*Pleasantville*, and *Election*, which earned her a Golden Globe nomination. Carrie Fisher (1956–2016) was an American actress, writer, and humorist best known
as Princess Leia in *Star Wars*. Her other credits include *The Blues Brothers* and *When Harry Met Sally
</item 2>

<item 3>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 3>

<item 4>
Dunston Checks In
Dunston Checks In is a 1996 American family comedy film starring Eric Lloyd, Graham Sack, Jason Alexander, Faye Dunaway, Rupert Everett, Paul Reubens, Glenn
Shadix, and introducing Sam the Orangutan as Dunston.

 It was written by John Hopkins and Bruce Graham and directed by Ken Kwapis.
</item 4>

<item 5>
In My Sleep
In My Sleep is a 2010 suspense thriller film written, directed and produced by film director Allen Wolf.

 It stars Philip Winchester, Lacey Chabert, Tim Draxl, Abigail Spencer and Kelly Overton.

 It also features Kirsten Vangsness from Criminal Minds in a cameo role and Tony Hale from Veep in a cameo as well.

 The story is about a massage therapist with chronic insomnia who fears he may have murdered a good friend while sleepwalking.
</item 5>

<item 6>
Ken Kwapis
Kenneth William "Ken" Kwapis (born August 17, 1957) is an American film and television director and screenwriter.

 He specialized in the single-camera sitcom in the 1990s and 2000s and has directed feature films such as "Sesame Street Presents Follow That Bird" (1985), "The
Sisterhood of the Traveling Pants" (2005), and "He's Just Not That into You" (2009).
</item 6>

<item 7>
The collection spans films and TV from 1947–2010: Bruce Willis’s dramas, action comedies and thrillers include *In Country* (Golden Globe-nominated), *Last Man
Standing* (a *Yojimbo* remake), *The Whole Nine Yards* and *Cop Out*. Other highlights: *The Bears and I*; teen comedies *Can’t Buy Me Love* and *The Night
Before*; *The Country Girl* (Oscar-winning screenplay
</item 7>

<item 8>
License to Wed
License to Wed is a 2007 American romantic comedy film starring Robin Williams, Mandy Moore and John Krasinski, and directed by Ken Kwapis.

 The film was released in theaters on July 3, 2007.
</item 8>

<item 9>
Barry Sandler
Barry Sandler (born February 23, 1947 in Buffalo, New York) is an American screenwriter and film producer.

 His career has spanned several decades, with the 1980s being his most prolific.

 The openly gay Sandler is perhaps best known for writing the 1982 film "Making Love", the first mainstream Hollywood film to deal seriously with issues of
homosexuality and coming out.

 Sandler discussed "Making Love" in the 1995 documentary film "The Celluloid Closet".
</item 9>

<item 10>
Marty Belafsky
Marty Belafsky (born September 19, 1975) is an American actor/comedian born in Los Angeles, California.

 He began acting professionally at age 13 and was soon cast as Louis Plumb on the short-lived NBC series "Hull High".

 Shortly thereafter, Belafsky landed the role of Crutchy in the Disney musical film, "Newsies".

 He continued acting through his teens, making appearances in such television shows as "The Wonder Years", "Great Scott" and "Step By Step" and the film
"Wrestling Ernest Hemingway".

 Belafsky also voiced Kent Swanson in the video game series "Dead Rising" released in 2006.
</item 10>

<item 11>
Freebie and the Bean
Freebie and the Bean is a 1974 American action-comedy film about two off-beat police detectives who wreak havoc in San Francisco attempting to bring down a
local organized crime boss.

 The picture, a precursor to the buddy cop film genre popularized a decade later, stars James Caan, Alan Arkin, Loretta Swit and Valerie Harper.

 Harper was nominated for the Golden Globe for New Star of the Year for playing the Hispanic wife of Alan Arkin.

 The film was directed by Richard Rush.

 An article in Rolling Stone magazine alleged that Stanley Kubrick called "Freebie and the Bean" the best film of 1974.

 Arkin and Caan would not appear in another movie together until the 2008 film adaptation of "Get Smart".
</item 11>

<item 12>
Comedienne (film)
Comedienne (Russian: Комедиантка , "Komediantka " ) is a 1923 Soviet silent romantic drama directed by Aleksandr Ivanovsky.
</item 12>

<item 13>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 13>

<item 14>
The 'Burbs
The 'Burbs is a 1989 American comedy thriller film directed by Joe Dante starring Tom Hanks, Bruce Dern, Carrie Fisher, Rick Ducommun, Corey Feldman, Wendy
Schaal and Henry Gibson.

 The film was written by Dana Olsen, who also has a cameo in the movie.

 The film pokes fun at suburban environments and their eccentric dwellers.
</item 14>

<item 15>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 15>

<item 16>
Sleepless in Seattle
Sleepless in Seattle is a 1993 American romantic comedy-drama film directed and co-written by Nora Ephron, based on a story by Jeff Arch.

 It stars Tom Hanks and Meg Ryan, alongside a supporting cast featuring Bill Pullman, Ross Malinger, Rob Reiner, Rosie O'Donnell, Gaby Hoffmann, Victor Garber,
and Rita Wilson.

 The film was a critical and commercial success, grossing over $220 million worldwide.
</item 16>

<item 17>
Carrie Fisher
Carrie Frances Fisher (October 21, 1956 – December 27, 2016) was an American actress, writer, and humorist.

 Fisher was known for playing Princess Leia in the "Star Wars" films; a role for which she was nominated for three Saturn Awards.

 Her other film roles included "Shampoo" (1975), "The Blues Brothers" (1980), "Hannah and Her Sisters" (1986), "The 'Burbs" (1989), "When Harry Met Sally..."
(1989), "Soapdish" (1991) and "The Women" (2008 film).

 She was nominated twice for the Primetime Emmy Award for Outstanding Guest Actress in a Comedy Series for her performances on the television series "30 Rock"
and "Catastrophe".

 She was posthumously made a Disney Legend in 2017.
</item 17>

<item 18>
Matthew Perry
Matthew Langford Perry (born August 19, 1969) is a Canadian-American actor, best known for his role as Chandler Bing on the long-running NBC television sitcom
"Friends", as well as his portrayal of Ron Clark in the 2006 television movie "The Ron Clark Story".
</item 18>

<item 19>
Dennis Fimple
Dennis Clarke Fimple (November 11, 1940 – August 23, 2002) was an American character actor.

 He appeared in a variety of TV shows including "Here Come the Brides", "Petticoat Junction", "Matt Houston", "M*A*S*H", "Centennial", "Simon & Simon", "Sledge
Hammer!

", "Knight Rider", "Quantum Leap" and "ER".

 He also had roles in films such as "Truck Stop Women" (1974), "The Apple Dumpling Gang" (1975), "Mackintosh and T.J." (1975), "Stay Hungry" (1976), "King Kong"
(1976), "The Shadow of Chikara" (1977), "Goin' South" (1978), "The Wild Women of Chastity Gulch" (1982) and "Maverick" (1994), and shared the lead in
"Bootleggers" (1974) and "Creature from Black Lake" (1976).
</item 19>

<item 20>
Heather Burns
Heather Burns (born April 7, 1975) is an American actress, known for her role as Miss Rhode Island in the 2000 film "Miss Congeniality".

 Her other film appearances include "You've Got Mail" (1998), "Two Weeks Notice" (2002) and "Bewitched" (2005).
</item 20>
=== END ITEM id=789c2c8ccae14a33 ===

=== ITEM id=f270c87803787380 ===
Gold sentences and facts:
Sentence 0: Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.
  Fact 0.0: Eucryphia is a small genus.
  Fact 0.1: Eucryphia consists of trees and large shrubs.
  Fact 0.2: Eucryphia is native to the south temperate regions of South America.
  Fact 0.3: Eucryphia is native to coastal eastern Australia.
Sentence 1:  Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.
  Fact 1.0: Eucryphia is sometimes placed in a family of its own, the Eucryphiaceae.
  Fact 1.1: More recent classifications place Eucryphia in the Cunoniaceae.
Sentence 2:  There are seven species, two in South America and five in Australia, and several named hybrids.
  Fact 2.0: Eucryphia has seven species.
  Fact 2.1: Two Eucryphia species are in South America.
  Fact 2.2: Five Eucryphia species are in Australia.
  Fact 2.3: Eucryphia has several named hybrids.
Sentence 3: Lepidozamia is a genus of two species of cycad, both endemic to Australia.
  Fact 3.0: Lepidozamia is a genus of cycad.
  Fact 3.1: Lepidozamia has two species.
  Fact 3.2: Both Lepidozamia species are endemic to Australia.

Retrieved items:
<item 1>
Leycesteria
Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
</item 1>

<item 2>
The entries describe two Mexican semi-desert succulents, Echeveria setosa and E. elegans, and the genus Yucca: 40–50 arid-American and Caribbean shrubs and
trees with tough, sword-shaped leaves and flower panicles. Featured yuccas range from coastal U.S. and Caribbean habitats (Y. aloifolia) to California and Baja
(Hesperoyucca whipplei), Texas and northeastern Mexico (Y. rupic
</item 2>

<item 3>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 3>

<item 4>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 4>

<item 5>
Echeveria
Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South
America.
</item 5>

<item 6>
Pterostyrax
Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in
China and Japan.

 They grow 4 - tall, with alternate, simple ovate leaves 6 - long and 4 - broad.

 The flowers are white, produced in dense panicles 8 - long.

 The fruit is an oblong dry drupe, with longitudinal ribs or narrow wings (the wings are absent in the related genus "Styrax", whence the name "Pterostyrax",
"winged styrax").
</item 6>

<item 7>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 7>

<item 8>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 8>

<item 9>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 9>

<item 10>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 10>

<item 11>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 11>

<item 12>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 12>

<item 13>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 13>

<item 14>
Eucommia
Eucommia is a genus of small trees now native to China, with a fossil record that shows a much wider distribution.

 The single living species, "Eucommia ulmoides", is near threatened in the wild, but is widely cultivated in China for its bark, and is highly valued in
herbology such as traditional Chinese medicine.
</item 14>

<item 15>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 15>

<item 16>
Lophodermium
Lophodermium is a genus of fungi within the family Rhytismataceae.

 The genus contains 145 species and has a global distribution.

 Species of this genus are usually observed producing zone lines, conidiomata and ascomata on dead fallen leaves, but at least some are known to colonize living
leaves.

 In many cases they then live inside the colonized leaf as a symptomless endobiont, where they are regarded as detritivores utilising dead plant matter.

 In a few cases they may kill all or part of the leaf prematurely, and there is a substantial literature dealing with those species as plant pathogens.

 The genus infects many different plant families but with a notable concentration in the family Pinaceae; many "Lophodermium" species are restricted to a single
host genus (or even species), but some, particularly those infecting grasses, may infect several genera.

 Some are economically important plant pathogens, such as those that cause needlecast disease in European Black Pine, Scots Pine and Red Pine in forestry and
christmas tree plantations.
</item 16>

<item 17>
Leitneria
Leitneria floridana (corkwood), the sole species in the genus Leitneria, is a deciduous dioecious shrub or small tree, found only in the southeastern United
States states of Arkansas, Florida, Georgia, Missouri and Texas.
</item 17>

<item 18>
Eriogonum
Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.

 The genus is found in North America and is known as wild buckwheat.

 This is a highly species-rich genus, and indications are that active speciation is continuing.

 It includes some common wildflowers such as the California buckwheat ("Eriogonum fasciculatum").
</item 18>

<item 19>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 19>

<item 20>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 20>
=== END ITEM id=f270c87803787380 ===

=== ITEM id=9f3cadfcd369ff23 ===
Gold sentences and facts:
Sentence 0: The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly .
  Fact 0.0: The Roosevelt Corollary was an addition to the Monroe Doctrine.
  Fact 0.1: President Theodore Roosevelt articulated the Roosevelt Corollary.
  Fact 0.2: Theodore Roosevelt articulated the Roosevelt Corollary in his State of the Union address in 1904.
  Fact 0.3: The Roosevelt Corollary was articulated after the Venezuela Crisis of 1902-03.
  Fact 0.4: The Roosevelt Corollary states that the United States will intervene in conflicts between European countries and Latin American countries.
  Fact 0.5: Under the Roosevelt Corollary, the United States intervenes to enforce legitimate claims of the European powers.
  Fact 0.6: Under the Roosevelt Corollary, the United States intervenes rather than having the Europeans press their claims directly.

Retrieved items:
<item 1>
Roosevelt Corollary
Roosevelt Corollary - wikipedia Roosevelt Corollary Jump to : navigation , search This article is part of a series about Theodore Roosevelt Political positions
Electoral history Early life Family The Naval War of 1812 Rough Riders Battle of San Juan Hill Governor of New York Governorship `` The Strenuous Life '' Vice
President of the United States 1900 McKinley - Roosevelt campaign `` Speak softly and carry a big stick '' President of the United States Presidency First term
McKinley assassination 1st inauguration Square Deal West Wing Coal strike Booker T. Washington dinner Venezuela crisis Roosevelt Corollary Second term 1904
campaign Election 2nd inauguration Conservation Antiquities Act Forest Service Pure Food and Drug Act FDA Swift & Co. v. United States Meat Inspection Act
Treaty of Portsmouth Nobel Prize FBI Panama Canal Great White Fleet 1912 election Republican Convention Progressive Party Convention New Nationalism
Assassination attempt Post Presidency African Expedition River of Doubt Expedition `` Citizenship in a Republic '' WWI volunteers Legacy Memorials Political
cartoon depicting Theodore Roosevelt using the Monroe Doctrine to keep European powers out of the Dominican Republic .
</item 1>

<item 2>
Roosevelt Corollary
It is a very nice twist on the Monroe Doctrine , and of course , it becomes very , very important because over the next 15 to 20 years , the United States will
move into Latin America about a dozen times with military force , to the point where the United States Marines become known in the area as `` State Department
Troops '' because they are always moving in to protect State Department interests and State Department policy in the Caribbean . So what Roosevelt does here ,
by redefining the Monroe Doctrine , turns out to be very historical , and it leads the United States into a period of confrontation with peoples in the
Caribbean and Central America , that was an imperative part of American imperialism . Roosevelt first used the Corollary to act in the Dominican Republic in
1904 , which at the time was severely indebted and becoming a failed state . The United States dispatched two warships and demanded the customs house be turned
over to U.S. negotiators , who then used a percentage of the proceeds to pay foreign creditors . This model -- in which United States advisors worked to
stabilize Latin American nations through temporary protectorates , staving off European action -- became known as `` dollar diplomacy '' .
</item 2>

<item 3>
Roosevelt Corollary
The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the
Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries
to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly . Roosevelt tied his policy to the Monroe
Doctrine , and it was also consistent with his foreign policy included in his Big Stick Diplomacy . Roosevelt stated that in keeping with the Monroe Doctrine ,
the United States was justified in exercising `` international police power '' to put an end to chronic unrest or wrongdoing in the Western Hemisphere . While
the Monroe Doctrine had sought to prevent European intervention , the Roosevelt Corollary was used to justify US intervention throughout the hemisphere . In
1934 , President Franklin D. Roosevelt renounced interventionism and established his Good Neighbor policy for the Western Hemisphere .
</item 3>

<item 4>
American entry into World War I
Congressman James Hay , Democrat of Virginia was the powerful chairman of the House Committee on Military Affairs . He repeatedly blocked prewar efforts to
modernize and enlarge the army . Preparedness was not needed because Americans were already safe , he insisted in January 1915 : Isolated as we are , safe in
our vastness , protected by a great navy , and possessed of an army sufficient for any emergency that may arise , we may disregard the lamentations and
predictions of the militarists . German Americans ( edit ) German Americans by this time usually had only weak ties to Germany ; however , they were fearful of
negative treatment they might receive if the United States entered the war ( such mistreatment was already happening to German - descent citizens in Canada and
Australia ) . Almost none called for intervening on Germany 's side , instead calling for neutrality and speaking of the superiority of German culture . As more
nations were drawn into the conflict , however , the English - languages press increasingly supporting Britain , while the German - American media called for
neutrality while also defending Germany 's position . Chicago 's Germans worked to secure a complete embargo on all arms shipments to Europe .
</item 4>

<item 5>
Roosevelt Corollary
Roosevelt ( uncle ) Robert Roosevelt ( uncle ) James Dunwoody Bulloch ( half - uncle ) Irvine Bulloch ( uncle ) Theodore Douglas Robinson ( nephew ) Corinne
Robinson ( niece ) Anna Eleanor Roosevelt ( niece ) Hall Roosevelt ( nephew ) ← William McKinley William Howard Taft → Foreign relations of the United States
Bilateral relations Africa East Burundi Comoros Djibouti Eritrea Ethiopia Kenya Madagascar Malawi Mauritius Mozambique Rwanda Seychelles Somalia South Sudan
Tanzania Uganda Zambia Zimbabwe Middle Angola Cameroon Central African Republic Chad Democratic Republic of the Congo Republic of the Congo Equatorial Guinea
Gabon São Tomé and Príncipe North Algeria Egypt Libya Morocco Sudan Tunisia Southern Botswana Lesotho Namibia South Africa Swaziland West Benin Burkina Faso
Cape Verde Ivory Coast The Gambia Ghana Guinea Guinea - Bissau Liberia Mali Mauritania Niger Nigeria Senegal Sierra Leone Togo Americas Caribbean Aruba Barbados
Cayman Islands Cuba Dominica Dominican Republic Grenada Haiti Jamaica St. Kitts and Nevis St. Lucia St. Vincent and the Grenadines Trinidad and Tobago Central
Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia
</item 5>

<item 6>
American wine
wine region and AVA portal All American Wineries U.S. winery and vineyard guide Free the Grapes : State wine shipment laws Doubtless as Good : Thomas Jefferson
's Dream for American Wine Fulfilled An online exhibition from the National Museum of American History , Smithsonian Institution American wine States Alabama
Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland
Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New Hampshire New Jersey New Mexico New York North Carolina North Dakota Ohio
Oklahoma Oregon Pennsylvania Rhode Island South Carolina South Dakota Tennessee Texas Utah Vermont Virginia Washington West Virginia Wisconsin Wyoming Wine by
country Africa Algeria Egypt Ethiopia Morocco Namibia South Africa Tanzania Tunisia Asia Armenia Azerbaijan Bhutan China Georgia India Iran Israel Japan Jordan
Kazakhstan Lebanon Nepal Palestine Philippines Vietnam Europe Albania Austria Belgium Bulgaria Croatia Cyprus Czech Republic Denmark France Germany Greece
Hungary Ireland Italy Latvia Liechtenstein Luxembourg Macedonia Malta Moldova Montenegro Netherlands Poland Portugal Romania Russia San Marino Serbia Slovakia
Slovenia Spain Sweden Switzerland Turkey Ukraine United Kingdom North America Canada Mexico United States Oceania Australia New Zealand South America Argentina
Bolivia Brazil Chile Paraguay Peru Uruguay Agriculture in the United States History History African - American history Industries Almond Apple Banana Blueberry
Cherry Christmas tree Citrus Corn Cotton Maple syrup Onion Pepper Rice Spinach Strawberry
</item 6>

<item 7>
Cuban War of Independence
Joseph E. Wisan wrote in an essay titled `` The Cuban Crisis As Reflected In The New York Press '' , published in `` American Imperialism '' in 1898 : `` In the
opinion of the writer , the Spanish -- American War would not have occurred had not the appearance of Hearst in New York journalism precipitated a bitter battle
for newspaper circulation . '' It has also been argued that the main reason the United States entered the war was its failed attempt to purchase Cuba from Spain
. Further information : Propaganda of the Spanish -- American War Hostilities started hours after the declaration of war when a contingent of US Navy ships
under Admiral William T. Sampson blockaded several Cuban ports . The Americans decided to invade Cuba and to start in Oriente , where the Cubans had almost
absolute control . They cooperated by establishing a beachhead and protecting the U.S. landing in Daiquiri . The first U.S. objective was to capture the city of
Santiago de Cuba in order to destroy Linares ' army and Cervera 's fleet .
</item 7>

<item 8>
American entry into World War I
To make the conflict seem like a better idea , he painted the conflict idealistically , stating that the war would `` make the world safe for democracy '' and
later that it would be a `` war to end war '' . The United States had a moral responsibility to enter the war , Wilson proclaimed . The future of the world was
being determined on the battlefield , and American national interest demanded a voice . Wilson 's definition of the situation won wide acclaim , and , indeed ,
has shaped America 's role in world and military affairs ever since . Wilson believed that if the Central Powers won , the consequences would be bad for the
United States . Germany would have dominated the continent and perhaps would gain control of the seas as well . Latin America could well have fallen under
Berlin 's control . The dream of spreading democracy , liberalism , and independence would have been shattered . On the other hand , if the Allies had won
without help , there was a danger they would carve up the world without regard to American commercial interests . They were already planning to use government
subsidies , tariff walls , and controlled markets to counter the competition posed by American businessmen .
</item 8>

<item 9>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 9>

<item 10>
Roosevelt Corollary
Econ Journal Watch , 4 ( 1 ) , 3 - 45 . Glickman , Robert Jay . Norteamérica vis - à - vis Hispanoamérica : ¿ opposición o asociación ? Toronto : Canadian
Academy of the Arts , 2005 . ISBN 0 - 921907 - 09 - 5 . Meiertöns , Heiko ( 2010 ) The Doctrines of US Security Policy - An Evaluation under International Law ,
Cambridge University Press , ISBN 978 - 0 - 521 - 76648 - 7 . Mitchell , Nancy . The Danger of Dreams : German and American Imperialism in Latin America ( 1999
) , Mitchener , Kris James , and Marc Weidenmier . `` Empire , public goods , and the Roosevelt Corollary . '' Journal of Economic History ( 2005 ) 64 # 5 pp
658 + Rabe , Stephen G. `` Theodore Roosevelt , the Panama Canal and the Roosevelt Corollary : Sphere of Influence Diplomacy , '' ch 16 in Serge Ricard , ed.
</item 10>

<item 11>
Roosevelt Corollary
Serge Ricard of the University of Paris goes even further , stating that the Roosevelt Corollary was not merely an addendum to the earlier Monroe Doctrine ,
through which the U.S. pledged to protect the Americas from European imperialist interventions . Rather , the Roosevelt Corollary was `` an entirely new
diplomatic tenet that epitomized his ' big stick ' approach to foreign policy . '' In other words , while the Monroe Doctrine sought to bar entry to the
European empires , the Roosevelt Corollary announced the United States intention to take their place . See also ( edit ) International relations portal
Government of the United States portal United States portal Wikisource has original text related to this article : Roosevelt Corollary History of the United
States ( 1865 -- 1918 ) United States territorial acquisitions New Imperialism Dollar Diplomacy Big Stick ideology Drago Doctrine Bush Doctrine References (
edit ) Jump up ^ Theodore Roosevelt , 26th President . Prod . David Grubin . By David Grubin and Geoffrey C. Ward . Perf . Walter LaFeber . David Grubin
Productions , Inc. , 1996 .
</item 11>

<item 12>
Roosevelt Corollary
In 1934 , Franklin D. Roosevelt further renounced interventionism and established his `` Good Neighbor policy '' that led to the annulment of the Platt
Amendment by the Treaty of Relations with Cuba in 1934 , and the negotiation of compensation for Mexico 's nationalization of foreign - owned oil assets in 1938
. Indeed , leaving unchallenged the emergence of dictatorships like that of Fulgencio Batista in Cuba , Rafael Leonidas Trujillo in the Dominican Republic ,
Anastasio Somoza in Nicaragua , and François Duvalier in Haiti were each considered to be `` Frankenstein dictators '' due to the mishandlings of the American
occupations in the countries . The era of the Good Neighbor Policy ended with the ramp - up of the Cold War in 1945 , as the United States felt there was a
greater need to protect the western hemisphere from Soviet influence . In 1954 , Secretary of State John Foster Dulles invoked the Monroe Doctrine and the
Roosevelt Corollary at the Tenth Pan-American Conference in Caracas , denouncing the intervention of Soviet Communism in Guatemala .
</item 12>

<item 13>
American entry into World War I
This sentiment played a major role in arousing fear of Germany , and suspicions regarding everyone of German descent who could not `` prove '' 100 % loyalty .
Preparedness movement ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template message ) Main article :
Preparedness Movement By 1915 , Americans were paying much more attention to the war . The sinking of the Lusitania had a strong effect on public opinion
because of the deaths of American civilians . That year , a strong `` Preparedness '' movement emerged . Proponents argued that the United States needed to
immediately build up strong naval and land forces for defensive purposes ; an unspoken assumption was that America would fight sooner or later .
</item 13>

<item 14>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 14>

<item 15>
Roosevelt Corollary
Contents ( hide ) 1 Use 1.1 Shift to the `` Good Neighbor '' policy 2 Criticism 3 See also 4 References 5 Bibliography Use ( edit ) See also : Overseas
interventions of the United States The Roosevelt Corollary was an addition to the Monroe Doctrine ; however , it could be seen as a departure . While the Monroe
Doctrine said European countries should stay out of Latin America , the Roosevelt Corollary took this further to say he had the right to exercise military force
in Latin American countries to keep European countries out . Historian Walter LaFeber wrote ( Roosevelt ) essentially turns the Monroe Doctrine on its head and
toes says the Europeans should stay out , but the United States has the right , under the doctrine , to go in to exercise police power to keep the Europeans out
of the way .
</item 15>

<item 16>
American entry into World War I
Their primary political motivation was to both prepare the US for war with Germany and to forge an enduring military alliance with Great Britain . This group
actively supported the Preparedness Movement and was strong among the Anglophile political establishment of the northeast , boasting such luminaries as former
President Theodore Roosevelt , Major General Leonard Wood , prominent attorney and diplomat Joseph Hodges Choate , former Secretary of War Henry Stimson ,
journalist Walter Lippman and Senators Henry Cabot Lodge , Sr. of Massachusetts and Elihu Root of New York . Public opinion ( edit ) A cosmopolitan group of
upper and upper - middle class businessmen based in the largest cities took the lead in promoting military preparedness and in defining how far America could be
pushed around before it would fight back . Many public figures hated war -- Secretary of State William Jennings Bryan was the most prominent , and he resigned
when he thought Wilson had become too bellicose . Grassroots opposition to American entry came especially from German and Irish elements . Parties ( edit ) A
surprising factor in the development of American public opinion was how little the political parties became involved .
</item 16>

<item 17>
Roosevelt Corollary
of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines , policies , concepts Presidential
doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama
Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell Rumsfeld Wolfowitz Policies and concepts Blowback Containment Domino theory
Non-interventionism Progressive realism Rollback Special Relationship Taiwan Relations Act United States intervention in Latin America Policy Monroe Doctrine (
1823 ) Platt Amendment ( 1901 -- 04 ) Roosevelt Corollary / Big Stick ideology ( 1904 ) Good Neighbor policy ( 1933 ) Dollar diplomacy Banana Wars Wars Mexican
-- American War ( 1846 - 48 ) Spanish -- American War ( 1898 ) Border War ( 1910 -- 19 ) United States involvement in the Mexican Revolution ( 1916 -- 19 )
Overt actions and occupations Paraguay expedition ( 1858 ) First Occupation of Cuba ( 1899 -- 1902 ) Panama -- Colombia separation and Hay -- Bunau - Varilla
Treaty ( 1903 ) Second Occupation of Cuba ( 1906 -- 09 ) Occupations of Honduras Occupation of Nicaragua (
</item 17>

<item 18>
Roosevelt Corollary
This was used to justify Operation PBSUCCESS that deposed the democratically elected President Jacobo Árbenz and installed the military regime of Carlos
Castillo Armas , the first in a series of military dictators in the country . Criticism ( edit ) The argument made by Mitchener and Weidenmier in 2006 in
support of the Roosevelt Corollary to the Monroe Doctrine has been criticized on the grounds that it `` represent ( s ) the one - sided approach that some
scholars bring to the study of imperialistic and hegemonic interventions and also highlight how arguments for the general utility of imperialism are
increasingly made and accepted . '' Christopher Coyne and Stephen Davies argue that a foreign policy modeled on the Roosevelt Corollary leads to negative
consequences both in national security terms and in terms of its effect on domestic politics . Critics , such as Noam Chomsky , have argued that the Roosevelt
Corollary was merely a more explicit imperialist threat , building on the Monroe Doctrine , indicating that the U.S. would intervene not only in defense of
South American states in the face of European imperialism , but would also use its muscle to obtain concessions and privileges for American corporations .
</item 18>

<item 19>
Truman Doctrine
Tajikistan Turkmenistan Uzbekistan East China Hong Kong Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives
Nepal Pakistan ( military relations ) Sri Lanka Southeast Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West
Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab
Emirates Yemen Europe East Belarus Bulgaria Czech Republic Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland
Latvia Lithuania Norway Sweden United Kingdom South Andorra Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San
Marino Serbia Slovenia Spain Vatican City West Austria Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji
Kiribati Marshall Islands Micronesia Nauru New Zealand Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii
Republic of Texas Russian Empire Soviet Union Multilateral relations Arab League European Union Latin America United Nations Third Border Initiative
International organizations ( hide ) Doctrines , policies , concepts Presidential doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor
policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell
</item 19>

<item 20>
Cuban War of Independence
) Jamaica ( 1655 ) Canary Islands ( 1657 ) Jamaica ( 1657 ) Jamaica ( 1658 ) North America ( 1702 -- 13 ) Chiloé ( 1712 ) Bahamas ( 1720 ) Banda Oriental ( 1735
-- 37 ) North America ( 1739 -- 48 ) Sacramento ( 1762 -- 63 ) Cuba ( 1762 ) Nicaragua ( 1762 ) Philippines ( 1762 ) Sacramento ( 1776 -- 77 ) North America (
1779 -- 83 ) Americas ( 1796 -- 1808 ) Río de la Plata ( 1806 -- 07 ) Ecuador ( 1809 ) Peru ( 1811 -- 24 ) Bolivia ( 1809 -- 25 ) Florida ( 1810 ) Paraguay (
1810 -- 11 ) Argentina ( 1810 -- 18 ) Mexico ( 1810 -- 21 ) Chile ( 1810 -- 26 ) El Salvador ( 1811 ) Uruguay ( 1811 ) Venezuela ( 1811 -- 23 ) Colombia ( 1815
-- 16 ) Colombia ( 1819 -- 20 ) Ecuador (
</item 20>
=== END ITEM id=9f3cadfcd369ff23 ===
