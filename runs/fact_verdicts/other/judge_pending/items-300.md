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

=== ITEM id=73da133407306f22 ===
Gold sentences and facts:
Sentence 0:  The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
  Fact 0.0: The first of the books was optioned by Universal Pictures.
  Fact 0.1: The option followed a bidding war over the manuscript.
Sentence 1:  The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film, and the oldest in terms of the overall film market .
  Fact 1.0: The company was founded in 1912.
  Fact 1.1: The company was founded by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour.
  Fact 1.2: The company is the oldest surviving film studio in the United States.
  Fact 1.3: The company is the world's fourth oldest film studio, after Gaumont, Pathé and Nordisk Film.
  Fact 1.4: The company is the oldest film studio in terms of the overall film market.

Retrieved items:
<item 1>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 1>

<item 2>
Field Enterprises
Field Enterprises was a private holding company founded on August 31, 1944, by Marshall Field III and others whose main asset was the "Chicago Sun".

 That same year the company acquired the book publishers Simon & Schuster and Pocket Books.
</item 2>

<item 3>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 3>

<item 4>
Midnite Movies
Midnite Movies is a line of B movies released first on VHS and later on DVD by MGM Home Entertainment.

 The line was begun by MGM in March 2001 following its acquisition of Orion Pictures, which bought out Filmways, the owner of American International Pictures.

 AIP had a library of B movies from the 1950s and 1960s that were science fiction, horror, and exploitation films.

 The "Midnite Movies" collection is primarily derived from the AIP library (including most of Roger Corman's and Vincent Price's horror movies) but also
included Hammer Film Productions, Amicus Productions, United Artists, and Empire International Pictures movies as well.

 The DVDs were first released as single films but most later releases would be double features on single double-sided discs.

 Sony Pictures Home Entertainment later became owners of the MGM library and continued the "Midnite Movies" line with distributor 20th Century Fox Home
Entertainment.

 All double feature titles released on the 20th Century Fox label were two-disc packages.

 By 2011, no new titles were forthcoming; the previous catalog titles slowly went out of print and the "Midnite Movies" website was taken down.
</item 4>

<item 5>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 5>

<item 6>
Simon Bloom
Simon Bloom is a series of young adult novels by Michael Reisman.

 Set in the fictional town of Lawnville, New Jersey, it is about a boy who finds a book that lets him control the laws of physics.

 The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
</item 6>

<item 7>
Jeremy Lewis
Peter Jeremy Lewis (born March 22, 1969) was the president and CEO of Big Fish Games, a developer, producer and distributor of casual games on a number of
platforms, including PC, Mac, Facebook, iPhone, iPad and Nintendo DS.

 Lewis, who is known as Jeremy, graduated from Amherst College and worked as a managing director at Goldman Sachs prior to joining Big Fish Games.

 As president and CEO of Big Fish Games, he led the company in a first round of financing, raising $83.6 million from Balderton Capital, General Catalyst
Partners, and Salmon River Capital.

 The common stock financing was the largest venture financing deal in Washington state that year and the biggest ever for a U.S. online gaming company.
</item 7>

<item 8>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 8>

<item 9>
Damien Broderick
Damien Francis Broderick (born 22 April 1944) is an Australian science fiction and popular science writer and editor of some 70 books.

 His science fiction novel "The Dreaming Dragons" (1980) introduced the trope of the generation time machine, his "The Judas Mandala" (1982) contains the first
appearance of the term "virtual reality," and his 1997 popular science book The Spike was the first to investigate the technological Singularity in detail.
</item 9>

<item 10>
List of The Simpsons comics
The following is a list of comic book series based on the animated TV show The Simpsons and published by Bongo Comics in the United States.

 The first comic strips based on "The Simpsons" appeared in 1991 in the magazine "Simpsons Illustrated" (not to be confused with the comic publications from
2012 bearing the same name), which was a companion magazine to the show.

 The comic strips were popular and a one-shot comic book entitled "Simpsons Comics and Stories", containing three different stories, was released in 1993 for
the fans.

 The book was a success and due to this, the creator of "The Simpsons", Matt Groening, and his companions Bill Morrison, Mike Rote, Steve Vance and Cindy Vance
created the publishing company Bongo Comics.

 By the end of 1993, Bongo was publishing four titles: "Simpsons Comics", "Bartman", "Radioactive Man" and "Itchy & Scratchy Comics".
</item 10>

<item 11>
Bogle-L'Ouverture Publications
Bogle-L’Ouverture Publications (BLP) is a radical London-based publishing company founded in 1968 by Guyanese activists Jessica Huntley (23 February 1927 – 13
October 2013) and Eric Huntley (born 25 September 1929).

 Named in honour of two outstanding liberation fighters in Caribbean history, Toussaint L'Ouverture and Paul Bogle, the company began operating during a period
in the UK when "books by Black authors or written with a sympathetic view of Black people’s history and culture were rare in mainstream bookshops in the UK."

 Alongside New Beacon Books (founded in 1966) and Allison & Busby (founded in 1967), BLP was one of the first black-owned independent publishing companies in
the UK.

 BLP has been described as "a small, unorthodox, self-financing venture that brought a radical perspective to non-fiction, fiction, poetry and children's
books."
</item 11>

<item 12>
Sounds True
Sounds True is a multimedia publishing company founded in 1985 by Tami Simon, with the mission of disseminating spiritual wisdom.

 The company is based in Louisville, Colorado, near Boulder, Colorado.

 The company publishes over 800 spoken-word audio and music recordings, books, multimedia learning resources, and online educational programs from those
prominent in the fields of spirituality, psychology, health, and healing, including NY-Times bestselling authors Eckhart Tolle, Pema Chodron, Geneen Roth, Jon
Kabat-Zinn, Clarissa Pinkola Estés, Andrew Weil, Brené Brown, and Caroline Myss.

 The company organizes and hosts an annual event, dedicated to personal growth and spiritual transformation, called The Wake Up Festival, in August of each
year, in Estes Park, Colorado.
</item 12>

<item 13>
Radha Bharadwaj
Radha Bharadwaj is an Indian filmmaker, film producer and screenwriter.

 She moved to the United States in her late teens to study film.

 Bharadwaj's screenwriting and directing feature debut is "Closet Land".

 The surreal psychological drama was released by Universal Pictures in 1991, making Radha Bharadwaj the first director of Indian descent to have a film released
by a major Hollywood studio.

 "Closet Land" stars Alan Rickman and Madeleine Stowe.

 Ron Howard and Brian Grazer produced the feature.

 The screenplay for "Closet Land" won the Nicholl Screenwriting Fellowship sponsored by the Academy of Motion Picture Arts and Sciences, among others.
</item 13>

<item 14>
Joshua Bloom
Joshua Simon Bloom (born June 8, 1974 in Washington, D.C.) is an American astrophysicist, full professor of astronomy at the University of California, Berkeley,
and was the CTO and co-founder of the machine-learning company wise.io (acquired by General Electric, 2016).

 He received a Bachelor of Arts in astronomy and astrophysics and physics from the Harvard College in 1996, an M.Phil from Cambridge University in 1997, and a
PhD in astronomy from the California Institute of Technology in 2002.

 He was a Junior Fellow of the Harvard Society of Fellows from 2002 to 2005.

 His astronomy research focuses on gamma-ray bursts and other astrophysical transients such as supernovae and tidal disruption events.

 He is author of the book "What Are Gamma-Ray Bursts?"

 published by Princeton University Press in 2011.
</item 14>

<item 15>
Applewood Books
Applewood Books is a book publishing company founded by Phil Zuckerman in 1976.

 They specialize in publishing exacting recreations of historic books, including complex reprints of children's art and pop-up books and other books published
by methods which duplicate antique publishing techniques.

 They have more than 2000 titles in print.

 In recent years, the company has been working to increase the number of reprints it publishes.

 In 2007, the company published over 300 titles.
</item 15>

<item 16>
John Dunning (film producer)
John Dunning (April 27, 1927–September 19, 2011) was a pioneering Canadian film producer from Montreal who co-founded the Canadian film production company
Cinépix and produced early works by notable Canadian directors David Cronenberg and Ivan Reitman.

 Dunning launched Cinépix with partner André Link in Montreal in the early 1960s.

 Their biggest commercial success—and the first Canadian box office hit—came with Reitman’s "Meatballs" (1979).
</item 16>

<item 17>
Some Kind of Fairy Tale
Some Kind of Fairy Tale is a 2012 novel by the British author Graham Joyce.

 A work of speculative fiction, it won the British Fantasy Society's Fantasy Novel of the Year award (the Robert Holdstock Award) in 2013.

 Film rights to the novel have been sold and a potential movie is in the development stage.
</item 17>

<item 18>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 18>

<item 19>
Simon &amp; Schuster
Simon & Schuster, Inc. ( ), a subsidiary of CBS Corporation, is an American publishing company founded in New York City in 1924 by Richard Simon and Max
Schuster.

 As of 2016, Simon & Schuster publishes 2,000 titles annually under 35 different imprints.
</item 19>

<item 20>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 20>
=== END ITEM id=73da133407306f22 ===

=== ITEM id=185c7c5de71e9d8a ===
Gold sentences and facts:
Sentence 0: Operalia, The World Opera Competition is an annual international competition for young opera singers.
  Fact 0.0: Operalia, The World Opera Competition is an annual international competition.
  Fact 0.1: Operalia is a competition for young opera singers.
Sentence 1:  Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti, Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
  Fact 1.0: Operalia was founded in 1993.
  Fact 1.1: Operalia was founded by Plácido Domingo.
  Fact 1.2: Operalia has helped launch the careers of several important artists.
  Fact 1.3: Operalia has helped launch the career of Joseph Calleja.
  Fact 1.4: Operalia has helped launch the career of Giuseppe Filianoti.
  Fact 1.5: Operalia has helped launch the career of Rolando Villazón.
  Fact 1.6: Operalia has helped launch the career of José Cura.
  Fact 1.7: Operalia has helped launch the career of Joyce DiDonato.
  Fact 1.8: Operalia has helped launch the career of Elizabeth Futral.
  Fact 1.9: Operalia has helped launch the career of Inva Mula.
  Fact 1.10: Operalia has helped launch the career of Ana María Martínez.
  Fact 1.11: Operalia has helped launch the career of Sonya Yoncheva.
Sentence 2: Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
  Fact 2.0: Sonya Yoncheva was born on 25 December 1981.
  Fact 2.1: Sonya Yoncheva’s Bulgarian name is Соня Йончева.
  Fact 2.2: Sonya Yoncheva is a Bulgarian operatic soprano.

Retrieved items:
<item 1>
Anna Aglatova
There, in 2006, she sang the role of "Susanna" at the "The Marriage of Figaro" which was performed at the Moscow International Performance Arts Center and was
directed by Tatjana Guerbaca while Teodor Currentzis was its conductor.

 In 2008 she became an All-Russian Festival winner, and next year became "Triumph prize" recipient.
</item 1>

<item 2>
Rita Fornia
Rita Fornia (17 July 1878 – 27 October 1922) was an American opera singer.

 She began her career in Europe at the beginning of the 20th century singing coloratura soprano roles.

 Early on in her career her voice darkened and dropped slightly causing her to focus more within the mezzo-soprano repertoire while still singing some soprano
roles.

 She joined the Metropolitan Opera company in 1907 where she performed regularly in mostly supporting roles until her retirement in 1922.

 She is best remembered today for portraying the role of the Abbess in the original production of Puccini's "Suor Angelica" in 1918.
</item 2>

<item 3>
Janet Williams (soprano)
Janet Williams is an American soprano who has won international critical acclaim for performances at the Metropolitan Opera, Berlin Staatsoper, Paris Opera,
Théâtre des Champs-Élysées, Opera de Lyon, Nice Opera, Théâtre Royal de la Monnaie, Opera Geneva, Frankfurt Opera, Cologne Opera, Leipzig Opera, San Francisco
Opera, Washington Opera, Dallas Opera, and Michigan Opera Theatre as well as in concerts throughout Europe, North America, Canada, Israel and Japan with
conductors including Vladimir Ashkenazy, Daniel Barenboim, Myung-whun Chung, Philippe Herreweghe, René Jacobs, Marek Janowski, Neeme Järvi, Raymond Leppard,
Fabio Luisi, Sir Neville Marriner, Nicholas McGegan, Zubin Mehta, Kent Nagano, John Nelson, Donald Runnicles, Gerard Schwarz and Michael Tilson Thomas.
</item 3>

<item 4>
Guanqun Yu
Guanqun Yu (; born 1982) is a Chinese soprano who has sung in opera houses and concert halls internationally.

 In 2008 she won the Belvedere International Singing Competition and in 2012 she placed 2nd in the Operalia, The World Opera Competition.

 She is particularly known for portraying heroines in the operas of Wolfgang Amadeus Mozart, Giacomo Puccini, and Giuseppe Verdi.
</item 4>

<item 5>
Operalia, The World Opera Competition
Operalia, The World Opera Competition is an annual international competition for young opera singers.

 Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti,
Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
</item 5>

<item 6>
Marie-Josée Lord
Marie-Josée Lord is a Haitian-born Canadian soprano.

 Lord was adopted from Haiti at the age of six and grew up in Lévis.

 She made her professional debut as Liù in Turandot in 2003 at the Opéra de Québec.

 She was particularly noted for her Suor Angelica in 2006.

 Her debut album of arias was released in 2011, becoming one of the Canadian label Atma's best-selling recordings.
</item 6>

<item 7>
Maria Katzarava
Maria Katzarava (born 1984) is an opera singer from Mexico who achieved international fame by winning first place in the Operalia competition in the opera and
zarzuela categories.

 Prior to this, she came to the attention of notable Mexican tenor Ramón Vargas, who helped her get a scholarship, and then won Mexico's Carlo Morelli national
singing competition in 2005, which earned her a debut at the Palacio de Bellas Artes.

 Since winning the Operalia competition, Katzarava has performed in Europe, where she currently lives, Asia and the Americas.

 She currently trains with soprano Mirella Freni.
</item 7>

<item 8>
Anna Nechaeva
After her debut, she performed such roles as "Iolanta" in an opera of the same name as well as "Liu" in "Turandot" and "Yaroslavna" in "Prince Igor".
</item 8>

<item 9>
Bogdan Volkov
Bogdan Volkov is a Russian operatic tenor.

 Born in Ukraine, one of the most young talented tenors of his generation.

 He is the winner of second prize at Plácido Domingo’s Operalia, The World Opera Competition in Guadalajara, Mexico in 2016 and first prize at the Paris Opera
Competition in 2015.
</item 9>

<item 10>
Andrea Carroll (soprano)
Andrea Carroll is an American soprano who has had an active international career in concerts and operas since 2012.

 A finalist in the 2015 Operalia, The World Opera Competition, she is particularly known for her performances with the Houston Grand Opera and the Vienna State
Opera.
</item 10>

<item 11>
Ao Li
Ao Li (born 8 February 1988) is a Chinese operatic bass-baritone and voice teacher who is particularly known for his performances at the San Francisco Opera.

 In 2013 he won first prize in the Operalia, The World Opera Competition and in 2014 he won the Metropolitan Opera National Council Auditions.
</item 11>

<item 12>
Barbara Frittoli
Barbara Frittoli (born 19 April 1967) is an Italian operatic soprano who has sung leading roles in opera houses throughout Europe and in the United States.

 She was born in Milan and graduated from the Milan Conservatory.

 She made her Metropolitan Opera debut in 1995 as Micaela in "Carmen" and has gone on to sing in over 80 performances there including Donna Elvira in "Don
Giovanni", Fiordiligi in "Così fan tutte", Angelica in "Suor Angelica", Desdemona in "Otello", the title role in "Luisa Miller", Amelia in "Simon Boccanegra",
Vitellia in "La clemenza di Tito" and Alicia Ford in "Falstaff".
</item 12>

<item 13>
Lucrezia Borgia (opera)
Lucrezia Borgia is a melodramatic opera in a prologue and two acts by Gaetano Donizetti.

 Felice Romani wrote the Italian libretto after the play "Lucrezia Borgia" by Victor Hugo, in its turn after the legend of Lucrezia Borgia.

 "Lucrezia Borgia" was first performed on 26 December 1833 at La Scala, Milan.
</item 13>

<item 14>
Sonya Yoncheva
Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
</item 14>

<item 15>
Rachel Willis-Sørensen
Rachel Willis-Sørensen (born 1984) is an American operatic soprano.

 She was a winner of the Metropolitan Opera National Council Auditions in 2010.

 In 2014, she won first prize, the Birgit Nilsson Prize, and the Zarzuela Prize of the Operalia competition.

 Other awards include first place in the 2009 Eleanor McCollum Competition for Young Singers in Houston and the 2010 Sara Tucker Grant from the Richard Tucker
Music Foundation.
</item 15>

<item 16>
Jane Rhodes
Jane Marie Andrée Rhodes (March 13, 1929 – May 7, 2011) was a French opera singer whose voice encompassed both the soprano and high mezzo-soprano ranges.

 Her most celebrated role was Carmen, which she sang in the opera's first ever staging at the Palais Garnier.

 She also created the roles of Isadora in Marcel Landowski's "Le Fou" and Maguelone in Georges Delerue's "Le Chevalier de Neige" and sang Renata in the first
recorded performance of Prokofiev's "The Fiery Angel".

 Admired for both her voice and her glamorous stage presence, she was nicknamed the "Bardot of the Opéra".

 She was married to conductor Roberto Benzi.
</item 16>

<item 17>
Norine Burgess
Norine Burgess is a Canadian singer.

 She is a graduate of the University of Calgary and the University of Toronto’s Opera School, mezzo-soprano.

 She received additional training as a member of the Canadian Opera Company (COC) Ensemble where she appeared in Electra, Suor Angelica, Lulu and Der
Rosenkavalier.

 Ms. Burgess also performed Le Nozze di Figaro(Cherubino), Ariadne auf Naxos (Dryad), La Traviata(Flora) and Die Zauberflöte (Second Lady) with the COC.

 Additional operatic successes include Le Nozze di Figaro (Cherubino) and Carmen (Mercedes) with the Vancouver Opera, Fenena in Nabucco with Manitoba Opera,
Albert Herring (Nancy) with the Calgary Opera and many appearances with the Edmonton Opera.
</item 17>

<item 18>
Anna Aglatova
Anna Khachaturovna Aglatova (Russian: Анна Хачатуровна Аглатова ) is a Russian soprano singer who was born in Kislovodsk and by 2004 joined the singing
department of the Gnessin State Musical College.

 Prior to it, she was a recipient of the "Sergei Leiferkus grant" from the Vladimir Spivakov Fund and in 2005 made her first public appearance at the Bolshoi
Theatre.

 Her career there, have not started with ease since her father didn't want her to work for Bolshoi.

 In 2003, she was a recipient of the first prize at the Bella voce International Competition and the same year participated at both the Christmas Festival at
Düsseldorf and the fourteenth annual Chaliapin Season at Mineralnye Vody.

 She also was a participant for "Irina Arkhipova Fund" and was a part of the Novosibirsk Opera and Ballet Theatre.
</item 18>

<item 19>
Jane Henschel
Jane Henschel (born 2 March 1952) is an American operatic mezzo soprano.

 Henschel, who was born in Wisconsin, studied at the University of Southern California, and then pursued further studies in Germany, where she has made her
home.

 Her numerous opera appearances include Baba the Turk in Igor Stravinsky's "The Rake’s Progress" with Glyndebourne Festival Opera, the Saito Kinen Festival
Matsumoto, and the Salzburg festival; Brangäne in Richard Wagner’s "Die Walküre" with Paris Opéra and the Los Angeles Opera; the Principessa in Giacomo
Puccini’s "Suor Angelica" with conductor Riccardo Chailly and the Royal Concertgebouw Orchestra; Blanche de la Force in Francis Poulenc’s "Dialogues des
Carmélites" in Amsterdam; Kostelnicka Buryjovka in Leoš Janáček’s "Jenůfa" under Seiji Ozawa in Japan; and the Kabanicka in Janáček’s "Katya Kabanova" at the
Salzburg Festival among others.
</item 19>

<item 20>
Anna Nechaeva
Anna Nechaeva is Russian soprano singer who was born in Saratov and used attend its Conservatory in 1996.

 Later she was offered to perform the role of "Tatiana" in "Eugene Onegin" at the Saint Petersburg Conservatory and by 2003 became a soloist at the Saint
Petersburg Opera where she continued her original role as well as other title roles in Giacomo Puccini's "Gianni Schicchi", Madama Butterfly, and "Suor
Angelica".

 From 2008 to 2011 she became a soloist at the Mikhaylovsky Theatre where she performed roles of "Nedda" in "Pagliacci" and "Rachel" in "The Jews" as well as
the title roles of "Rusalka" and of course "Tatiana" in "Eugene Onegin".

 In 2012, she made her first public appearance with Bolshoi Theatre where she sang in "The Enchantress" portraying "Nastasya" becoming soloist there the same
year.
</item 20>
=== END ITEM id=185c7c5de71e9d8a ===

=== ITEM id=666d2ebd347bda93 ===
Gold sentences and facts:
Sentence 0: The Country Music Hall of Fame and Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
  Fact 0.0: The Country Music Hall of Fame and Museum is in Nashville, Tennessee.
  Fact 0.1: The Country Music Hall of Fame and Museum is one of the world's largest museums dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.2: The Country Music Hall of Fame and Museum is one of the world's largest research centers dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.3: The Country Music Hall of Fame and Museum was chartered in 1964.
  Fact 0.4: The Country Music Hall of Fame and Museum has amassed one of the world's most extensive musical collections.
Sentence 1: Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville , Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org
  Fact 1.0: The Country Music Hall of Fame and Museum was established in 1961.
  Fact 1.1: The Country Music Hall of Fame and Museum is located at 222 5th Ave S, Nashville, Tennessee 37203.
  Fact 1.2: The type of the Country Music Hall of Fame and Museum is Hall of fame.
  Fact 1.3: The Country Music Hall of Fame and Museum had 1.1 million visitors in 2015.
  Fact 1.4: The director of the Country Music Hall of Fame and Museum is Kyle Young.
  Fact 1.5: The website of the Country Music Hall of Fame and Museum is www.countrymusichalloffame.org.

Retrieved items:
<item 1>
Country Music Hall of Fame and Museum
The Country Music Hall of Fame ( edit ) Membership in the Country Music Hall of Fame , the highest honor a country music professional can receive , is extended
to performers , songwriters , broadcasters , musicians , and executives in recognition of their contributions to the development of country music . The Country
Music Hall of Fame honor was created in 1961 by the Country Music Association ( CMA ) ; the first inductees were Hank Williams , Jimmie Rodgers , and Fred Rose
. Roy Acuff , the first living artist to join the Hall of Fame , was elected in 1962 . The most recent inductees ( class of 2017 ) are Jerry Reed , Don Schlitz
and Alan Jackson . Over the Hall of Fame 's history , the number of new members inducted each year has varied from one to twelve ( no nominee was inducted in
1963 , no candidate having received sufficient votes ) . The election procedure is as follows : A small CMA nominating committee drafts slates of candidates
from each category ; categories have been defined variously over the years .
</item 1>

<item 2>
Rock and Roll Hall of Fame
The museum was dedicated on September 1 , 1995 , with the ribbon being cut by an ensemble that included Yoko Ono and Little Richard , among others , before a
crowd of more than 10,000 people . The following night an all - star concert was held at the stadium . It featured Chuck Berry , Bob Dylan , Al Green , Jerry
Lee Lewis , Aretha Franklin , Bruce Springsteen , Iggy Pop , John Fogerty , John Mellencamp , and many others . In addition to the Hall of Fame inductees , the
museum documents the entire history of rock and roll , regardless of induction status . Hall of Fame inductees are honored in a special exhibit located in a
wing that juts out over Lake Erie . Economic impact ( edit ) Since 1986 , the Rock and Roll Hall of Fame has selected new inductees .
</item 2>

<item 3>
Country Music Hall of Fame and Museum
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
Country Music Hall of Fame and Museum
Nearly 200,000 sound recordings , including an estimated 98 % of all pre-World War II country recordings released commercially Approximately 500,000 photographs
More than 30,000 moving images on film , video and digital formats , including Glen Campbell narrating the history of country music ; rare documentary footage
of a father and son buck - dancing at the 1932 Old - time Fiddlers ' Convention in Star , North Carolina ; and archival footage featuring Hall of Fame members
the Jordanaires , the Louvin Brothers , Patsy Montana , Webb Pierce , Marty Robbins , Jimmie Rodgers , and Carl Smith . Hundreds of historic musical instruments
, featuring Mother Maybelle Carter 's Gibson L - 5 , Earl Scruggs 's banjo , Bob Wills 's fiddle , and Bill Monroe 's mandolin .
</item 4>

<item 5>
Country Music Hall of Fame and Museum
In addition to the galleries , the museum has the 776 - seat CMA Theater , the Taylor Swift Education Center , and multi-purpose event rental spaces . Other
historic properties of the Country Music Hall of Fame and Museum include the letterpress operation Hatch Show Print ( located inside the museum ) and Historic
RCA Studio B ( located on Music Row ) , Nashville 's oldest surviving recording studio , where recordings by Elvis Presley , Dolly Parton , Waylon Jennings ,
and many others were made . The Country Music Hall of Fame and Museum has developed multiple platforms to make its collection accessible to a wider audience .
From weekly instrument demonstrations to its flagship songwriting program for schools , Words & Music , the museum offers an aggressive schedule of educational
programs . The museum also operates CMF Records , a Grammy - winning re-issue label ( The Complete Hank Williams and Night Train to Nashville : Music City
Rhythm & Blues , 1945 - 1970 ) ; and CMF Press , a book publishing arm that releases exhibit - related books in cooperation with Vanderbilt University Press and
other major trade publishing houses .
</item 5>

<item 6>
Country Music Hall of Fame and Museum
Nashville , Tenn. : Country Music Foundation , 1990 . N.B. : The structure as described in this document is the original one which had opened in 1967 ; the book
( amply ill . in b&w and col . ) describes the work , collections , etc. of the center 's Hall of Fame , Museum ( which includes a library ) , and recording
studio , and also gives an account of the development and various aspects of the country music industry . ISBN 0 - 915608 - 12 - X References ( edit ) ^ Jump up
to : `` About '' . Country Music Hall of Fame . Retrieved January 14 , 2016 . Jump up ^ McCall , Michael ( 2012 ) . The Encyclopedia of Country Music Second
Edition . Oxford University Press . pp. 105 -- 106 . ISBN 0195395638 . Jump up ^ `` Home '' . Studio B. Retrieved August 26 , 2017 . Jump up ^ `` Country Music
Hall of Fame promotes four to VP roles '' . Nashville Post .
</item 6>

<item 7>
Rock and Roll Hall of Fame
Sam Phillips of Sun Studios fame and many others were stunned and disappointed that it ended up in Cleveland . `` The hall of fame should 've been in Memphis ,
certainly , '' wrote Peter Guralnick , author of an acclaimed two - volume Elvis Presley biography . Cleveland may also have been chosen as the organization 's
site because the city offered the best financial package . As The Plain Dealer music critic Michael Norman noted , `` It was $65 million ... Cleveland wanted it
here and put up the money . '' Co-founder Jann Wenner later said , `` One of the small sad things is we did n't do it in New York in the first place , '' but
then added , `` I am absolutely delighted that the Rock and Roll Hall of Fame and Museum is in Cleveland . '' During early discussions on where to build the
Hall of Fame and Museum , the Foundation 's board considered the Cuyahoga River . Ultimately , the chosen location was along East Ninth Street in downtown
Cleveland by Lake Erie , east of Cleveland Stadium .
</item 7>

<item 8>
Country Music Hall of Fame and Museum
Contents ( hide ) 1 History of the museum 2 Current museum 3 The Country Music Hall of Fame 4 The Museum collection 5 Architecture and design 6 Timeline 7
Senior leadership 8 See also 9 Further reading 10 References 11 External links History of the museum ( edit ) The Country Music Hall of Fame and Museum is one
of the world 's largest and most active popular music research centers and the world 's largest repository of country music artifacts . Early in the 1960s , as
the Country Music Association 's campaign to publicize country music was accelerating , CMA leaders determined that a new organization was needed to operate a
country music museum and to carry out research and education activities beyond CMA 's scope as a trade organization . Toward this end , the nonprofit Country
Music Foundation ( CMF ) was chartered by the state of Tennessee in 1964 to collect , preserve , and publicize information and artifacts relating to the history
of country music . Through CMF , industry leaders raised money to build the Country Music Hall of Fame and Museum , which opened on April 1 , 1967 .
</item 8>

<item 9>
Country Music Hall of Fame and Museum
Nashville Post . February 17 , 2015 . Retrieved January 19 , 2016 . External links ( edit ) Wikimedia Commons has media related to Country Music Hall of Fame
and Museum . Official website ( hide ) Nashville landmarks Existing AT&T Building Belmont Mansion Bicentennial Capitol Mall State Park Bluebird Café Bridgestone
Arena Centennial Park Cheekwood Country Music Hall of Fame First Tennessee Park Fort Nashborough Fort Negley Frist Center for the Visual Arts Gaylord Opryland
Resort Grand Ole Opry Greer Stadium The Hermitage Life & Casualty Tower Memorial Gymnasium Music City Center Nashville City Cemetery Nashville International
Airport Nashville Zoo at Grassmere Nissan Stadium Parthenon Ryman Auditorium Schermerhorn Symphony Center John Seigenthaler Pedestrian Bridge Tennessee
Performing Arts Center Tennessee State Capitol Tennessee State Museum Tennessee Tower Union Station Vanderbilt Stadium Former Opryland USA Starwood Amphitheatre
Sulphur Dell Coordinates : 36 ° 09 ′ 29.80 '' N 86 ° 46 ′ 34.18 '' W ﻿ / ﻿ 36.1582778 ° N 86.7761611 ° W ﻿ / 36.
</item 9>

<item 10>
Country Music Hall of Fame and Museum
Timeline ( edit ) 1961 : Country Music Association established the Country Music Hall of Fame 1964 : CMA chartered the not - for - profit Country Music
Foundation ( CMF ) , which operates the Country Music Hall of Fame and Museum 1967 : Country Music Hall of Fame and Museum opened on Music Row 1987 : Museum
earned accreditation from the American Alliance of Museums 2000 : December 31 , museum closed its doors on Music Row 2001 : May 17 , museum opened in downtown
Nashville 2013 : October 12 , Hatch Show Print opened to the public 2014 : New expansion opened , more than doubling the size of the building 2015 : For the
first time , the museum had more than one million visitors in a calendar year Senior leadership ( edit ) Kyle Young , CEO Sharon Brawner , Senior Vice President
of Marketing and Sales Carolyn Tate , Senior Vice President of Museum Services Nina Burghard , Senior Vice President of Financial Services and Operations Lisa
Purcell , Vice President of Development See also ( edit ) Country music portal List of Country Music Hall of Fame inductees Further reading ( edit ) The Country
Music Hall of Fame & Museum .
</item 10>

<item 11>
Country Music Hall of Fame and Museum
Similarly , modular exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor . Architect : Tuck - Hinton Architects , PLC
Exhibit Designer : Ralph Appelbaum Associates Inc .
</item 11>

<item 12>
Country Music Hall of Fame and Museum
Award recipients are determined through a two - stage balloting process ; the first round of voting narrows each category to five candidates ; the second round
selects winners . The large select committee of electors that votes on Hall of Fame membership is composed of CMA members who have participated in the country
music industry for at least ten years . New Hall of Fame members receive special recognition in ceremonies at the Country Music Hall of Fame and Museum . Bas -
relief portraits cast in bronze honoring each Hall of Fame member were originally displayed at the Tennessee State Museum in downtown Nashville until the
Country Music Hall of Fame and Museum opened its own building in April 1967 ; in this barn - roofed facility at the head of Music Row , the bronze plaques
comprised a special exhibit . Today the plaques are displayed in a seventy - foot - high rotunda at the museum 's enlarged downtown Nashville facility . The
museum collection ( edit ) The museum 's archival and library storage , allows for the cultivation of the museum 's collection and includes more than 2.5
million artifacts .
</item 12>

<item 13>
Rock and Roll Hall of Fame
There are exhibits about soul music , the Fifties , Sun Records , Atlantic Records , hip hop music , Cleveland 's rock and roll legacy , the music of the
Midwest , rock and roll radio and dee - jays , and the many protests against rock and roll . This gallery also has exhibits that focus on individual artists ,
including the Beatles , the Rolling Stones , Jimi Hendrix and others . Finally , the Ahmet M. Ertegun Exhibition Hall includes two theaters , one of which
features a film about the roots of rock and roll and one that features films on various subjects . The first floor of the museum is the entrance level . It
includes a cafe , a stage that the museum uses for various special performances and events throughout the year , and a section called `` Backstage Stories . ''
The second floor includes several interactive kiosks that feature programs on one - hit wonders and the Songs That Shaped Rock and Roll . This level also
includes a gallery with artifact - filled exhibits about Les Paul , Alan Freed , Sam Phillips and the evolution of audio technology . Visitors enter the Hall of
Fame section of the museum on the third floor .
</item 13>

<item 14>
Country Music Hall of Fame and Museum
Current museum ( edit ) To become more accessible , in May 2001 the Country Music Hall of Fame and Museum moved to a new , 130,000 - square - foot ( 12,000 m )
facility in the heart of downtown Nashville 's arts and entertainment district . In 2014 , the museum unveiled a $100 million expansion , doubling its size to
350,000 square feet of galleries , archival storage , education classrooms , retail stores , and special event space . In the museum 's core exhibition , Sing
Me Back Home : A Journey Through Country Music , visitors are immersed in the history and sounds of country music , its origins and traditions , and the stories
and voices of many of its architects . The story is revealed through artifacts , photographs , and text panels , recorded sound , vintage video , and
interactive touchscreens . Sing Me Back Home is enhanced by numerous , rotating limited - engagement exhibits . The new ACM Gallery and the Dinah and Fred
Gretsch Family Gallery offer visitors a hands - on immersion into today 's country music with artifacts from today 's country stars and a series of technology -
enhanced activities .
</item 14>

<item 15>
Country Music Hall of Fame and Museum
Located at the head of Music Row , the museum was erected on the site of a small Nashville city park . At this point , artifacts began to be displayed and a
small library was begun in a loft above one of the museum 's galleries . Early in the 1970s the basement of the museum building was partially complete , and
library expansion began , embracing not only recordings but also books and periodicals , sheet music and songbooks , photographs , business documents , and
other materials . At the outset , CMA staff had run the museum , but by 1972 the museum ( already governed by its own independent board of directors ) acquired
its own small staff , which has steadily increased to over 150 full - time professionals . Building expansion took place in 1974 , 1977 , and 1984 to store and
display the museum 's growing collection of costumes , films , historic cars , musical instruments , and other artifacts . An education department was created
to conduct ongoing programs with Middle Tennessee schools , an oral history program was begun , and a publications department was launched to handle books , as
well as the Journal of Country Music .
</item 15>

<item 16>
Country Music Hall of Fame and Museum
Country Music Hall of Fame and museum - wikipedia Country Music Hall of Fame and museum Jump to : navigation , search This article needs additional citations
for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) (
Learn how and when to remove this template message ) Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville ,
Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org The Country Music Hall of Fame and
Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American
vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
</item 16>

<item 17>
Country Music Hall of Fame and Museum
The building 's front windows resemble piano keys . The tower on top of the Rotunda that extends down the Hall of Fame is a replica of the distinctive diamond -
shaped WSM radio tower , which was originally built in 1932 just south of Nashville and is still in operation . The Rotunda itself is replete with symbolic
architectural elements . For example , the exterior of this cylindrical structure can be viewed variously as a drum kit , a rural water tower , or grain silo .
The four disc tiers of the Rotunda 's roof evoke the evolution of recording technology -- the 78 , the vinyl LP , the 45 , and the CD . Stone bars on the
Rotunda 's outside wall symbolize the notes of the Carter Family 's classic song `` Will the Circle Be Unbroken , '' while the title of the song rings the
interior of the structure . The Hall of Fame member 's plaques housed within the Rotunda are reminiscent of notes on a musical staff .
</item 17>

<item 18>
Country Music Hall of Fame and Museum
1582778 ° N 86.7761611 ° W ﻿ / 36.1582778 ; - 86.7761611 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Country_Music_Hall_of_Fame_and_Museum&oldid=817101743 '' Categories : American country music American music awards
Music halls of fame Halls of fame in Tennessee Music museums in Tennessee Museums in Nashville , Tennessee Institutions accredited by the American Alliance of
Museums Organizations established in 1964 Museums established in 1967 1961 establishments in Tennessee Country Music Hall of Fame inductees Hidden categories :
Use mdy dates from October 2017 Articles needing additional references from May 2016 All articles needing additional references Coordinates on Wikidata Talk
Contents About Wikipedia Deutsch Español فارسی Français 한국어 Bahasa Indonesia Italiano Nederlands 日本 語 Norsk Русский Simple English Svenska 中文 Edit links This
page was last edited on 26 December 2017 , at 04 : 35 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply .
</item 18>

<item 19>
Nashville’s Country Music Hall of Fame and Museum preserves and interprets American country music. The nonprofit Country Music Foundation was chartered in 1964,
and the museum opened in 1967; it moved downtown in 2001 and more than doubled in size in 2014. Its exhibits, education programs, Hatch Show Print and historic
RCA Studio B complement a collection of over 2.5 million artifacts, including recordings, photographs, instruments and clothing. The Hall of Fame honors major
</item 19>

<item 20>
Country Music Hall of Fame and Museum
Solid , earthy materials native to the Mid-South -- wood , concrete , steel , and stone -- were used in the building 's construction as a reminder of the music
's strong roots in the lives of working Americans . Georgia yellow pine adorns the floors of the Conservatory and is also found in the Hall of Fame Rotunda the
Ford Theater . Crab Orchard Stone from the East Tennessee mountains lend a homey , rustic touch to the Conservatory 's `` front porch '' atmosphere and is also
found on the Rotunda 's walls . The large steel beams supporting the Conservatory 's glass ceiling and walls conjure up images of rural railroad bridges . In
another transportation metaphor , the cascading water along the Grand Staircase calls to mind the mighty rivers that have inspired so much of our nation 's
music and have physically connected musicians in various regions of the nations . Musical symbolism continues within the museum galleries . Hardwood floors ,
curtain - like exhibit - case fronts , and low hanging lights suspended by cables create the backstage atmosphere of the Third Floor . Similarly , modular
exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor .
</item 20>
=== END ITEM id=666d2ebd347bda93 ===

=== ITEM id=0c6843de598e3686 ===
Gold sentences and facts:
Sentence 0: Dr. Seuss' The Cat in the Hat is a 2003 American family comedy film directed by Bo Welch.
  Fact 0.0: The Cat in the Hat is a Dr. Seuss film.
  Fact 0.1: The Cat in the Hat is a 2003 film.
  Fact 0.2: The Cat in the Hat is an American film.
  Fact 0.3: The Cat in the Hat is a family comedy film.
  Fact 0.4: The Cat in the Hat was directed by Bo Welch.
Sentence 1: Robert W. "Bo" Welch III (born November 30, 1951) is an American production designer and director.
  Fact 1.0: Robert W. 'Bo' Welch III was born November 30, 1951.
  Fact 1.1: Robert W. 'Bo' Welch III is an American production designer.
  Fact 1.2: Robert W. 'Bo' Welch III is an American director.

Retrieved items:
<item 1>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 1>

<item 2>
My Favorite Martian (film)
My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and
Ray Walston, based on the 1960s television series of the same name in which Walston starred.

 It was directed by Donald Petrie and written by Sherri Stoner and Deanna Oliver, based on the television series created by John L. Greene.

 Creatures were created by Amalgamated Dynamics from designs by Jordu Schell.

 The film grossed $36.8 million domestically against a budget of $65 million.
</item 2>

<item 3>
Nitish Roy
Nitish Roy is an Indian film art director, production designer, and costume designer in Hindi cinema and a Bengali Film Director, who is also known for his work
with art cinema directors, Shyam Benegal, Mrinal Sen and Govind Nihlani, Hindi mainstream cinema, directors like Rajkumar Santoshi, as well as international
directors like Mira Nair and Gurinder Chadha.
</item 3>

<item 4>
Fritz the Cat (film)
Fritz the Cat is a 1972 American adult animated comedy film written and directed by Ralph Bakshi.

 It was Bakshi's feature film debut and is loosely based on the Fritz the Cat comic strips by Robert Crumb.

 It was the first animated feature film to receive an X rating in the United States.
</item 4>

<item 5>
Tommy Atkins (director)
Tommy Atkins was an American director of the silent and early sound film eras.

 Born on July 18, 1887 in Springfield, Massachusetts, he would make his entrance into the film industry as the assistant director to Ralph Ince on the 1920
silent film, "Out of the Snows".

 It would be another eight years before he would make another film, again as assistant director, this time for FBO Pictures, on another silent film, "Crooks
Can't Win".

 He'd work as the assistant director on another sixteen films between 1928 and 1934, the most notable of which would be 1933's "Morning Glory", directed by
Lowell Sherman and starring Katharine Hepburn and Douglas Fairbanks Jr..

 In 1934 he would be given the chance to helm his first picture, "The Silver Streak", which was one of the top money-makers for RKO Pictures that year.

 He would only direct two more films, the second of which, "Hi, Gaucho!

", he would also write the story for.
</item 5>

<item 6>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 6>

<item 7>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 7>

<item 8>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 8>

<item 9>
The Cat in the Hat (film)
Dr. Seuss' The Cat in the Hat is a 2003 American family comedy film directed by Bo Welch.

 It is based on the 1957 Dr. Seuss book "of the same name".

 The film stars Mike Myers in the title role of the Cat in the Hat, and Dakota Fanning as Sally.

 Sally's brother (who is unnamed in the book and the 1971 TV special), Conrad, is portrayed by Spencer Breslin.

 The film is the second feature-length Dr. Seuss adaptation after the 2000 holiday film "How the Grinch Stole Christmas".
</item 9>

<item 10>
Heavy Traffic
Heavy Traffic is a 1973 American adult animated comedy-drama film written and directed by Ralph Bakshi.

 The film, which begins, ends, and occasionally combines with live-action, explores the often surreal fantasies of a young New York cartoonist named Michael
Corleone, using pinball imagery as a metaphor for inner-city life.

 "Heavy Traffic" was Bakshi and producer Steve Krantz's follow-up to the film "Fritz the Cat".

 Though producer Krantz made varied attempts to produce an R-rated film, "Heavy Traffic" was given an X rating by the MPAA.

 The film received positive reviews and is widely considered to be Bakshi's biggest critical success.
</item 10>

<item 11>
Bo Welch
Robert W. "Bo" Welch III (born November 30, 1951) is an American production designer and director.
</item 11>

<item 12>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 12>

<item 13>
That Darn Cat!
That Darn Cat!

 is a 1965 American Walt Disney Productions thriller comedy film starring Hayley Mills (in her last of the six films she made for the Walt Disney Studios) and
Dean Jones (starring in his first film for Disney) in a story about bank robbers, a kidnapping and a mischievous cat.

 The film was based on the 1963 novel "Undercover Cat" by Gordon and Mildred Gordon and was directed by Robert Stevenson.

 The title song was written by the Sherman Brothers and sung by Bobby Darin.

 The 1997 remake includes a cameo appearance by Dean Jones.
</item 13>

<item 14>
That Darn Cat (1997 film)
That Darn Cat is a 1997 American mystery comedy film starring Christina Ricci and Doug E. Doug.

 It is a remake of the 1965 film "That Darn Cat!

", which in turn was based on the book "Undercover Cat" by Gordon and Mildred Gordon.

 It is directed by British TV veteran Bob Spiers (most famous for "Fawlty Towers", as well as "Spice World") and written by Scott Alexander and Larry
Karaszewski, best known for "Ed Wood" and the first two "Problem Child" films.
</item 14>

<item 15>
The Muppets (film)
The Muppets is a 2011 American musical comedy film and the seventh theatrical film featuring the Muppets.

 The film is directed by James Bobin, written by Jason Segel and Nicholas Stoller, produced by David Hoberman and Todd Lieberman, and stars Segel, Amy Adams,
Chris Cooper and Rashida Jones, as well as Muppet performers Steve Whitmire, Eric Jacobson, Dave Goelz, Bill Barretta, David Rudman, Matt Vogel, and Peter Linz.

 Bret McKenzie served as music supervisor, writing four of the film's five original songs, and Christophe Beck composed the film's score.

 In "The Muppets", devoted fan Walter, his brother Gary, and Gary's girlfriend Mary help Kermit the Frog reunite the disbanded Muppets, as they must raise $10
million to save the Muppet Theater from Tex Richman, a businessman who plans to demolish the studio to drill for oil.
</item 15>

<item 16>
Nicholas Hytner
Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.

 He was previously the Artistic Director of London's National Theatre.

 His major successes while director include "Miss Saigon", "The History Boys" and "One Man, Two Guvnors".
</item 16>

<item 17>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 17>

<item 18>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 18>

<item 19>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 19>

<item 20>
Winnie the Pooh (2011 film)
The film is directed by Stephen Anderson and Don Hall, adapted from Milne's books by a story team led by Burny Mattinson, produced by Peter Del Vecho, Clark
Spencer, John Lasseter, and Craig Sost, and narrated by John Cleese.
</item 20>
=== END ITEM id=0c6843de598e3686 ===
