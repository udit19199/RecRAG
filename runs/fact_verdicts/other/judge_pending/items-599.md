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

This file has 6 items.

=== ITEM id=95329e7ebab6b0a1 ===
Gold sentences and facts:
Sentence 0: Triumph of the Will (German: Triumph des Willens ) is a 1935 German propaganda film directed, produced, edited, and co-written by Leni Riefenstahl.
  Fact 0.0: Triumph of the Will's German title is Triumph des Willens.
  Fact 0.1: Triumph of the Will is a 1935 German propaganda film.
  Fact 0.2: Leni Riefenstahl directed Triumph of the Will.
  Fact 0.3: Leni Riefenstahl produced Triumph of the Will.
  Fact 0.4: Leni Riefenstahl edited Triumph of the Will.
  Fact 0.5: Leni Riefenstahl co-wrote Triumph of the Will.
Sentence 1: The End of America is a 2008 documentary film directed by Annie Sundberg and Ricki Stern, adapted from Naomi Wolf's 2007 book, "".
  Fact 1.0: The End of America is a 2008 documentary film.
  Fact 1.1: Annie Sundberg directed The End of America.
  Fact 1.2: Ricki Stern directed The End of America.
  Fact 1.3: The End of America is adapted from Naomi Wolf's 2007 book.

Retrieved items:
<item 1>
Olympia (1938 film)
Olympia is a 1938 German documentary film written, directed and produced by Leni Riefenstahl, documenting the 1936 Summer Olympics, held in the Olympic Stadium
in Berlin, Germany.

 The film was released in two parts: "Olympia 1.

 Teil — Fest der Völker" (Festival of Nations) and "Olympia 2.

 Teil — Fest der Schönheit" (Festival of Beauty).

 It was the first documentary feature film of the Olympic Games ever made.

 Many advanced motion picture techniques, which later became industry standards but which were groundbreaking at the time, were employed —including unusual
camera angles, smash cuts, extreme close-ups, placing tracking shot rails within the bleachers, and the like.

 The techniques employed are almost universally admired, but the film is controversial due to its political context.

 Nevertheless, the film appears on many lists of the greatest films of all time, including "Time" magazine's "All-Time 100 Movies."
</item 1>

<item 2>
The Wolf of Wall Street (2013 film)
The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir
of the same name by Jordan Belfort.

 It recounts Belfort's perspective on his career as a stockbroker in New York City and how his firm Stratton Oakmont engaged in rampant corruption and fraud on
Wall Street that ultimately led to his downfall.

 Leonardo DiCaprio (who was also a producer) stars as Belfort, with Jonah Hill as his business partner and friend Donnie Azoff, Margot Robbie as his wife Naomi
Lapaglia and Kyle Chandler as Patrick Denham, the FBI agent who tries to bring him down.

 Matthew McConaughey, Rob Reiner, Jon Favreau, Joanna Lumley and Jean Dujardin also star.
</item 2>

<item 3>
Reunion (1989 film)
The story is centred on the "enchanted friendship" of two teenagers in 1933 Germany.

 Hans Strauss (Christien Anholt) is the son of a Jewish doctor and Konradin Von Lohenburg (Samuel West) is from an aristocratic family.

 The background is the rise of Nazism.

 Jason Robards plays the older Hans in the 1970s as he prepares to travel to Germany for the first time since the 1930s.

 The film was shot on location in Berlin, New York and Stuttgart.

 "Reunion" was nominated for a Golden Palm at the 1989 Cannes Film Festival.
</item 3>

<item 4>
Race to Nowhere
Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
</item 4>

<item 5>
The End of America (film)
The End of America is a 2008 documentary film directed by Annie Sundberg and Ricki Stern, adapted from Naomi Wolf's 2007 book, "".

 The film analyzes policy changes made during the Bush Administration, and makes the case that these changes threaten American democracy.
</item 5>

<item 6>
The Sorrow and the Pity
The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy
government and Nazi Germany during World War II.

 The film uses interviews with a German officer, collaborators, and resistance fighters from Clermont-Ferrand.

 They comment on the nature of and reasons for collaboration.

 The reasons include antisemitism, anglophobia, fear of Bolsheviks and Soviet invasion, the desire for power, and simple caution.
</item 6>

<item 7>
Love Begins at 20
Love Begins at 20 is a 1936 American comedy film directed by Frank McDonald and written by Dalton Trumbo and Tom Reed, based on the 1929 play "Broken Dishes" by
Martin Flavin.

 The film stars Hugh Herbert, Patricia Ellis, Warren Hull, Hobart Cavanaugh, Dorothy Vaughan and Clarence Wilson.

 The film was released by Warner Bros. on August 22, 1936.
</item 7>

<item 8>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 8>

<item 9>
Tom Cruise filmography
Tom Cruise is an American actor and producer who made his film debut with a minor role in the 1981 romantic drama "Endless Love".

 Two years later he made his breakthrough by starring in the romantic comedy "Risky Business" (1983), which garnered Cruise his first nomination for the Golden
Globe Award for Best Actor – Motion Picture Musical or Comedy.

 In 1986, Cruise played a fighter pilot in the Tony Scott-directed action drama "Top Gun" (the highest-grossing film that year), and also starred opposite Paul
Newman in the Martin Scorsese-directed drama "The Color of Money".

 Two years later he played opposite Dustin Hoffman in the Academy Award for Best Picture-winning drama "Rain Man" (1988), and also appeared in the Golden
Raspberry Award for Worst Picture-winning romantic drama "Cocktail" (1988).

 In doing so Cruise became the first and only person as of 2014 to star in a Best Picture Oscar winner and a Worst Picture Razzie winner in the same year.
</item 9>

<item 10>
Viennese Girls
Viennese Girls (German:Wiener Mädeln) is a 1945 historical musical film directed by Willi Forst and starring Forst, Anton Edthofer and Judith Holzmeister.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It was the third film in Forst's "Viennese Trilogy" which also included "Operetta" (1940) and "Vienna Blood" (1942).

 The film was finished in 1945, during the closing days of the Second World War.

 This led to severe delays in its release, which eventually took place in 1949 in two separate versions.

 One was released by the Soviet-backed Sovexport in the Eastern Bloc and the other by Forst.
</item 10>

<item 11>
Cannibal boom
The cannibal boom is a period in the history of exploitation film, lasting roughly from 1977 to 1981, where cannibal films were at the peak of their popularity
in Grindhouse theaters and cinema.

 Though Umberto Lenzi started the cannibal genre with his film "Man from Deep River" in 1972, it was not until Ruggero Deodato released his film "Last Cannibal
World" in 1977 that the concept of cannibal films began to catch on.

 Although five cannibal films were made in 1977 and 1978, none were released in 1979 (though Deodato's "Cannibal Holocaust" was in the works).

 In February 1980, Deodato released "Cannibal Holocaust", which was the start of a chain of seven similar films to be made and released in the same year.

 The following year, however, in 1981, only two cannibal films were made (one of them was "Cannibal Ferox", second in notoriety only to "Cannibal Holocaust").
</item 11>

<item 12>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 12>

<item 13>
Empire (1964 film)
Empire is a 1964 American black and white silent film written, produced, and directed by Andy Warhol.

 It consists of eight hours and five minutes of continuous slow motion footage of the Empire State Building in New York City.

 Abridged showings of the film were never allowed, and supposedly the unwatchability of the film was an important part of the reason the film was created.

 However, a legitimate Italian VHS produced in association with the Andy Warhol Museum in 2000 contains only an extract of 60 minutes.

 Its use of the long take "in extremis" is an extension of Warhol's earlier work the previous year with "Sleep".

 Warhol employed Rob Trains to be the projectionist for a screening of the film.

 Trains miscalculated and mixed the order and speed of the reels for the eight-hour movie.

 After a positive review in "The New York Times", Warhol actually liked the "mistake" and employed Trains for the entire summer.
</item 13>

<item 14>
Max Ophüls
Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France
(1933–1940 and 1950–1957), and the United States (1947–1950).

 He made nearly 30 films, the latter ones being especially notable: "La Ronde" (1950), "Le Plaisir" (1952), "The Earrings of Madame de..." (1953) and "Lola
Montès" (1955).
</item 14>

<item 15>
Concorde Affaire '79
Concorde Affaire '79 (1979) (Italian: "Affare Concorde" ), also known as The Concorde Affair, is an Italian action thriller directed by Ruggero Deodato and
written by Ernesto Gastaldi and Renzo Genta.

 Released in the same year as "The Concorde ... Airport '79" and featuring actor Joseph Cotten, who appeared in "Airport '77", the film was an attempt by
producers to take advantage of the success of the "Airport" film franchise of the 1970s.
</item 15>

<item 16>
Good Bye, Lenin!
Good Bye, Lenin!

 is a 2003 German tragicomedy film, directed by Wolfgang Becker.

 The cast includes Daniel Brühl, Katrin Saß, Chulpan Khamatova, and Maria Simon.

 Most scenes were shot at the Karl-Marx-Allee in Berlin and around Plattenbauten near Alexanderplatz.
</item 16>

<item 17>
Apocalypse Now
Apocalypse Now is a 1979 American epic war film directed, produced, and co-written by Francis Ford Coppola.

 It was co-written by John Milius with narration written by Michael Herr.

 It stars Marlon Brando, Robert Duvall, Martin Sheen, Frederic Forrest, Albert Hall, Sam Bottoms, Larry Fishburne, and Dennis Hopper.

 The screenplay, written by Milius, adapts the story of Joseph Conrad's novella "Heart of Darkness", changing its setting from late nineteenth-century Congo to
the Vietnam War.

 It draws from Herr's "Dispatches" and Werner Herzog's "Aguirre, the Wrath of God" (1972).

 The film revolves around Captain Benjamin L. Willard (Sheen) on a secret mission to assassinate Colonel Kurtz, a renegade who is presumed insane.
</item 17>

<item 18>
Triumph of the Will
Triumph of the Will (German: Triumph des Willens ) is a 1935 German propaganda film directed, produced, edited, and co-written by Leni Riefenstahl.

 It chronicles the 1934 Nazi Party Congress in Nuremberg, which was attended by more than 700,000 Nazi supporters.

 The film contains excerpts from speeches given by Nazi leaders at the Congress, including Adolf Hitler, Rudolf Hess and Julius Streicher, interspersed with
footage of massed Sturmabteilung (SA) and Schutzstaffel (SS) troops and public reaction.

 Hitler commissioned the film and served as an unofficial executive producer; his name appears in the opening titles.

 The film's overriding theme is the return of Germany as a great power, with Hitler as the leader who will bring glory to the nation.

 Because the film was made after the 1934 Night of the Long Knives (on 30 June) many prominent Sturmabteilung (SA) members are absent—they were murdered in that
Party purge, organised and orchestrated by Hitler to replace the SA with the Schutzstaffel (SS) as his main paramilitary force.
</item 18>

<item 19>
Betrayal (1929 film)
Betrayal was a 1929 drama film produced for Famous Players-Lasky and released by Paramount Pictures.

 The film is the last silent film directed by Lewis Milestone, the last silent performance by Gary Cooper, the last silent performance by Germany's Emil
Jannings, and the only onscreen pairing of Cooper and Jannings.

 It is considered a lost film.
</item 19>

<item 20>
Town Without Pity
Town Without Pity (German: Stadt ohne Mitleid) is a 1961 American, Swiss, and West German international co-production drama film directed by Gottfried
Reinhardt.

 Produced by The Mirisch Corporation, the film stars Kirk Douglas, Christine Kaufmann, and E. G. Marshall.

 Coincidentally, this movie came out the same year that John A. Bennett, to this day the last man executed by the U.S. Army, was hanged for raping an
11-year-old girl.
</item 20>
=== END ITEM id=95329e7ebab6b0a1 ===

=== ITEM id=6abd12189286c0bd ===
Gold sentences and facts:
Sentence 0:  It featured Reese Witherspoon and Paul Rudd, prior to both becoming considerably bigger film stars.
  Fact 0.0: The film featured Reese Witherspoon and Paul Rudd.
  Fact 0.1: Reese Witherspoon and Paul Rudd were in the film before both became considerably bigger film stars.
Sentence 1:  Born in New Orleans and raised in Tennessee, she began her career as a child actress, making her professional screen debut in "The Man in the Moon" (1991), for which she was nominated for a Young Artist Award.
  Fact 1.0: The actress was born in New Orleans.
  Fact 1.1: The actress was raised in Tennessee.
  Fact 1.2: The actress began her career as a child actress.
  Fact 1.3: The actress made her professional screen debut in 'The Man in the Moon' (1991).
  Fact 1.4: The actress was nominated for a Young Artist Award for her debut in 'The Man in the Moon'.

Retrieved items:
<item 1>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 1>

<item 2>
Paul Soniat
Paul Soniat is the Director of the New Orleans City Park Botanical Gardens.

 He was born at the old Touro Hospital in New Orleans.

 His family has been in New Orleans since 1727 and he grew up and later lived on the street bearing his family name.

 Paul is a self-taught piano player, and has released two CDs, absorbing the sights, sounds, and flavor of New Orleans.

 His first CD, titled "Born in New Orleans", was released in April 2005.

 His second CD was released after Hurricane Katrina hit the Gulf coast and the New Orleans' levees failed.

 This second CD is appropriately titled "Below the Water Line".
</item 2>

<item 3>
Overnight Delivery
Overnight Delivery is a 1998 romantic comedy film directed by Jason Bloom.

 It was rated PG-13 by the MPAA and released direct-to-video.

 It featured Reese Witherspoon and Paul Rudd, prior to both becoming considerably bigger film stars.
</item 3>

<item 4>
Jacques Natanson
French writer Jacques Natanson (15 May 1901 – 19 May 1975) first became involved in the movies in 1929 when one of his plays was adapted for the screen.

 He enjoyed a fruitful collaboration with Max Ophüls, on such films as "La Ronde" (1951, earning an Academy Award nomination), "Le Plaisir" (1952) and "Lola
Montès" (1955).
</item 4>

<item 5>
City of New Orleans (train)
The City of New Orleans is an Amtrak passenger train which operates on an overnight schedule between Chicago and New Orleans.

 The train is a successor to the Illinois Central Railroad's "Panama Limited".

 The present name was revived in 1981.
</item 5>

<item 6>
Reese Witherspoon
Laura Jeanne Reese Witherspoon ( ; born March 22, 1976) is an American actress, producer, and entrepreneur.

 Born in New Orleans and raised in Tennessee, she began her career as a child actress, making her professional screen debut in "The Man in the Moon" (1991), for
which she was nominated for a Young Artist Award.

 Following breakout roles in "" (1992) and "Jack the Bear" (1993), she starred in the comedy-drama "Pleasantville" (1998), for which she won the Young Hollywood
Award for Breakthrough Performance.

 Her leading role of Tracy Flick in "Election" (1999) was nominated for a Golden Globe Award.
</item 6>

<item 7>
Nicolas Cage
Nicolas Kim Coppola (born January 7, 1964), known professionally as Nicolas Cage, is an American actor, director and producer.

 During his early career, Cage starred in a variety of films such as "Valley Girl" (1983), "Racing with the Moon" (1984), "Birdy" (1984), "Peggy Sue Got
Married" (1986), "Raising Arizona" (1987), "Moonstruck" (1987), "Vampire's Kiss" (1989), "Wild at Heart" (1990), "Fire Birds" (1990), "Honeymoon in Vegas"
(1992), and "Red Rock West" (1993).
</item 7>

<item 8>
Chloe (film)
Chloe is a 2009 erotic thriller film directed by Atom Egoyan, a remake of the 2003 French film "Nathalie...".

 It stars Julianne Moore, Liam Neeson, and Amanda Seyfried in the title role.

 Its screenplay was written by Erin Cressida Wilson, based on the earlier French film, written by Anne Fontaine.
</item 8>

<item 9>
Anastasia Horne
Anastasia Nicole "Ana" Horne (born August 5, 1978 in Claremont, California) is a former American actress and singer who has appeared on television and in the
theater.

 Her last television role was "Lori" on the MTV series "Undressed" in 2000.

 She also starred as "Lark Madison-Scanlon" on the daytime soap opera "Port Charles" from 1997 to 1999.

 As a teenager, she was cast as "Ana" on the long-running NBC/The Disney Channel series "Kids Incorporated" from 1984, to 1985, and 1991 to the end of the
series in 1994.
</item 9>

<item 10>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 10>

<item 11>
Emayatzy Corinealdi
Emayatzy Evett Corinealdi ( ; born January 14, 1980) is an American actress.

 She is best known for her leading role in the Ava DuVernay film "Middle of Nowhere" (2012).
</item 11>

<item 12>
The Notebook
The Notebook is a 2004 American romantic drama film directed by Nick Cassavetes and based on the 1996 novel of the same name by Nicholas Sparks.

 The film stars Ryan Gosling and Rachel McAdams as a young couple who fall in love in the 1940s.

 Their story is narrated from the present day by an elderly man (portrayed by James Garner) telling the tale to a fellow nursing home resident (played by Gena
Rowlands, who is Cassavetes's mother).
</item 12>

<item 13>
Doreen Ketchens
Doreen Ketchens (born October 3, 1966 in New Orleans, Louisiana) is a jazz clarinetist, who performs Dixieland and Trad Jazz.

 She is one of the first and few female bandleaders in New Orleans, and a musical educator.

 She has performed at concert halls and music festivals, at U.S. Embassies and decades of weekly performances in Dixieland's tradition in the Royal Street
Performing Arts Zone in the French Quarter of New Orleans with her band, Doreen's Jazz New Orleans.

 Ketchens has performed for four U.S. Presidents: Bill Clinton, George Bush Sr., Ronald Reagan and Jimmy Carter, and is widely considered one of the cultural
ambassadors of New Orleans and of the traditional music
</item 13>

<item 14>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 14>

<item 15>
Annie Belle
Annie Brilland (born 10 December 1956) is a French actress and social worker.

 Her acting career began in 1974 and throughout the seventies, has had a series of varied roles in both French and Italian cinema, working with such directors
as Jean Rollin, Ruggero Deodato and Joe D'Amato.
</item 15>

<item 16>
Lamman Rucker
Lamman Rucker (born October 6, 1971) is an American actor.

 Rucker began his career on the daytime soap operas "As the World Turns" and "All My Children", before roles in Tyler Perry's films "Why Did I Get Married?

", "Why Did I Get Married Too?

", and "Meet the Browns", and its television adaptation.

 In 2016, he began starring as Jacob Greenleaf in the Oprah Winfrey Network drama series, "Greenleaf".
</item 16>

<item 17>
Nancy Schreiber
Nancy Schreiber (born June 27, 1949) is an American cinematographer known for her work on "Chain of Desire", "Dead Beat", "The Celluloid Closet", "November",
and "The Nines".
</item 17>

<item 18>
The Night Before (1988 film)
The Night Before is a 1988 film starring Keanu Reeves and Lori Loughlin.

 Reeves plays Winston Connelly, the so-called high school nerd and vice president of the astronomy club.

 Loughlin plays Tara Mitchell, the pretty and popular head cheerleader who also happens to be the local police chief's daughter.

 The Tagline was: "You lost your father's car, sold your prom date and a guy called 'Tito' wants you dead.

 It's a date that's the time of your life."

 It was filmed and set entirely in Los Angeles, California.
</item 18>

<item 19>
Middle of Nowhere (2012 film)
Middle of Nowhere is a 2012 independent feature film written and directed by Ava DuVernay and starring Emayatzy Corinealdi, David Oyelowo, Omari Hardwick and
Lorraine Toussaint.

 The film was the winner of the Directing Award for U.S. Dramatic Film at the 2012 Sundance Film Festival.
</item 19>

<item 20>
Rachelle Henry
Rachelle Henry (born December 16, 2000) is an American teen actress and filmmaker.

 She played the role of Sandy Hobbs in the TLC (TV network) Series "Escaping the Prophet"and Lissa Golaski in "Depth", the film prequel to the Soma (video game)
by Frictional Games.

 She is also known for directing and producing short films containing messages of social influence and coming of age themes including "MISSING" and "Almost
Boyfriends".
</item 20>
=== END ITEM id=6abd12189286c0bd ===

=== ITEM id=aeca845e958eb1b3 ===
Gold sentences and facts:
Sentence 0: The film was directed by Robert Mulligan , and starred Gary Grimes as Hermie , Jerry Houser as his best friend Oscy , Oliver Conant as their nerdy young friend Benjie , Jennifer O'Neill as Hermie 's mysterious love interest , and Katherine Allentuck and Christopher Norris as a pair of girls whom Hermie and Oscy attempt to seduce . Mulligan also has an uncredited role as the voice of the adult Hermie . Maureen Stapleton ( Allentuck 's real - life mother ) also appears in a small , uncredited voice role ( calling after Hermie as he leaves the house in an early scene , and after he enters his room in a later scene ) .
  Fact 0.0: Robert Mulligan directed the film.
  Fact 0.1: Gary Grimes starred as Hermie.
  Fact 0.2: Jerry Houser starred as Hermie's best friend Oscy.
  Fact 0.3: Oliver Conant played Benjie, a nerdy young friend of Hermie and Oscy.
  Fact 0.4: Jennifer O'Neill played Hermie's mysterious love interest.
  Fact 0.5: Katherine Allentuck and Christopher Norris played a pair of girls whom Hermie and Oscy attempt to seduce.
  Fact 0.6: Robert Mulligan has an uncredited role as the voice of the adult Hermie.
  Fact 0.7: Maureen Stapleton is Katherine Allentuck's real-life mother.
  Fact 0.8: Maureen Stapleton has a small, uncredited voice role.
  Fact 0.9: Maureen Stapleton's voice calls after Hermie as he leaves the house in an early scene.
  Fact 0.10: Maureen Stapleton's voice calls after Hermie as he enters his room in a later scene.
Sentence 1: Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104 minutes Country United States Language English Budget $1 million Box office $32,063,634
  Fact 1.0: Summer of '42 has a theatrical release poster.
  Fact 1.1: Summer of '42 was directed by Robert Mulligan.
  Fact 1.2: Summer of '42 was produced by Richard A. Roth.
  Fact 1.3: Summer of '42 was written by Herman Raucher.
  Fact 1.4: Summer of '42 starred Jennifer O'Neill, Gary Grimes, Jerry Houser and Oliver Conant.
  Fact 1.5: Summer of '42 was narrated by Robert Mulligan.
  Fact 1.6: Summer of '42 had music by Michel Legrand.
  Fact 1.7: Summer of '42 had cinematography by Robert Surtees.
  Fact 1.8: Summer of '42 was edited by Folmar Blangsted.
  Fact 1.9: Summer of '42 was distributed by Warner Bros. Pictures.
  Fact 1.10: Summer of '42 was released on April 18, 1971.
  Fact 1.11: Summer of '42 has a running time of 104 minutes.
  Fact 1.12: Summer of '42 is a United States production.
  Fact 1.13: Summer of '42 is in English.
  Fact 1.14: Summer of '42 had a budget of $1 million.
  Fact 1.15: Summer of '42 had a box office of $32,063,634.

Retrieved items:
<item 1>
Summer of '42
On the Billboard 200 , it debuted on 9 / 11 / 1971 and peaked at # 52 on 11 / 20 / 1971 . Summer of ' 42 : Original Motion Picture Score No . Title Length 1 .
`` Summer of ' 42 ( Main Theme ) '' 3 : 51 2 . `` Summer Song '' 4 : 21 3 . `` The Bacchanal '' 1 : 48 4 . `` Lonely Two '' 2 : 04 5 . `` The Danger '' 2 : 13 6
. `` Montage : But Not Picasso / Full Awakening '' 3 : 32 7 . `` High I.Q '' 2 : 11 8 . `` The Summer Knows '' 1 : 47 9 . `` The Entrance to Reality '' 3 : 04
10 . `` La Guerre '' 3 : 15 11 . `` Los Manos de Muerto '' 3 : 29 12 . `` Awakening Awareness '' 2 : 26 13 .
</item 1>

<item 2>
Summer of '42
The film is recognized by American Film Institute in these lists : 2002 : AFI 's 100 Years ... 100 Passions -- Nominated 2005 : AFI 's 100 Years of Film Scores
-- Nominated Sequel ( edit ) In 1973 , the film was followed by Class of ' 44 , a slice - of - life film made up of vignettes about Herman Raucher and Oscar
Seltzer 's experiences in college . Class of ' 44 involves the boys facing army service in the last year of World War II . The only crew member from Summer of '
42 to return to the project was Raucher himself , who wrote the script ; a new director and composer were brought in to replace Mulligan and Legrand . Of the
principal four cast members of Summer of ' 42 , only Jerry Houser and Gary Grimes returned for prominent roles , with Oliver Conant making two brief appearances
totaling less than two minutes of screen time . Jennifer O'Neill did not appear in the film at all , nor was the character of Dorothy mentioned . The film is
noted for featuring a young , slim John Candy briefly appearing in his first film role .
</item 2>

<item 3>
Summer of '42
Summer of ' 42 - wikipedia Summer of ' 42 Jump to : navigation , search Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard
A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand
Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104
minutes Country United States Language English Budget $1 million Box office $32,063,634 Summer of ' 42 is a 1971 American coming - of - age comedy - drama film
based on the memoirs of screenwriter Herman Raucher . It tells the story of how Raucher , in his early teens on his 1942 summer vacation on Nantucket Island (
off the coast of Cape Cod ) , embarks on a one - sided romance with a young woman , Dorothy , whose husband had gone off to fight in World War II .
</item 3>

<item 4>
Summer of '42
Alternate sequel ( edit ) In 2002 , O'Neill claimed to have obtained the rights to make a sequel to Summer of ' 42 , based on a short story she wrote , which
took place in an alternate reality where Herman Raucher had a son and divorced his wife , went back to Nantucket in 1962 with a still - living Oscar Seltzer ,
and encountered Dorothy again and married her . As of 2017 , this project -- which O'Neill had hoped to produce with Lifetime television -- has not been
realized , and it is unknown whether O'Neill is still attempting to get it produced , or if Raucher consented to its production . See also ( edit ) List of
American films of 1971 References ( edit ) Jump up ^ `` SUMMER OF ' 42 ( X ) '' . British Board of Film Classification . 1971 - 04 - 15 . Retrieved 2013 - 02 -
06 . Jump up ^ `` Summer of ' 42 , Box Office Information '' . The Numbers . Retrieved January 12 , 2012 . ^ Jump up to : Park , Louis Hillary ( May 2002 ) .
</item 4>

<item 5>
Summer of '42
The 1973 song `` Summer ( The First Time ) '' by Bobby Goldsboro has almost exactly the same subject and apparent setting , although there is no direct credited
link . Bryan Adams has , however , credited the film as being a partial inspiration for his 1985 hit `` Summer of ' 69 '' . Garth Brooks ' 1993 hit `` That
Summer '' features a similar story of a coming - of - age male in a romance with an older female . Film and television ( edit ) In Stanley Kubrick 's 1980 film
version of Stephen King 's The Shining , Wendy ( Shelley Duvall ) is shown watching Summer of ' 42 on television ( a brief clip of the scene featuring Hermie
helping Dorothy bring her groceries in the house is playing on the television in the background during the scene ) . An episode of the 1970s sitcom Happy Days
was loosely based upon Summer of ' 42 , with Richie Cunningham befriending a Korean War widow . The film 's title formed the basis of a Season 7 episode of The
Simpsons , `` Summer of 4 Ft. 2 '' .
</item 5>

<item 6>
Summer of '42
Archived from the original on January 29 , 2009 . Jump up ^ Jennifer O'Neill in 2002 tv-now.com Retrieved August 11 , 2006 Archived August 29 , 2006 , at the
Wayback Machine . Jump up ^ Theatermania.com , Starry , Starry Morning : Charles Nelson 's Casts and Forecasts . Retrieved September 3 , 2007 Jump up ^ Summer
of ' 42 Plus Twenty usatoday.com . Retrieved July 6 , 2006 . External links ( edit ) www.hermanraucher.com Summer of ' 42 on IMDb Summer of ' 42 at the TCM
Movie Database Summer of ' 42 by Andy Williamson -- The Wordslinger dated April 14 ,
</item 6>

<item 7>
Summer of '42
wikipedia.org/w/index.php?title=Summer_of_%2742&oldid=803913855 '' Categories : 1971 films English - language films 1970s comedy - drama films 1970s coming - of
- age films 1970s teen films American biographical films American comedy - drama films American coming - of - age films American films Film scores by Michel
Legrand Films about vacationing Films about virginity Films directed by Robert Mulligan Films set in 1942 Films set in Massachusetts Films set on beaches Films
set on islands Films set on the home front during World War II Films that won the Best Original Score Academy Award Nantucket , Massachusetts Warner Bros.
</item 7>

<item 8>
Summer of '42
Retrieved September 3 , 2010 . Jump up ^ Internet Movie Database : Summer of ' 42 Business Data IMDb.com Retrieved July 3 , 2006 . Jump up ^ `` Summer of ' 42 (
1971 ) -- Misc Notes '' . TCM.com . Retrieved February 8 , 2012 . Jump up ^ `` AFI 's 100 Years ... 100 Passions Nominees '' ( PDF ) . Retrieved August 20 ,
2016 . Jump up ^ `` AFI 's 100 Years of Film Scores Nominees '' ( PDF ) . Retrieved August 20 , 2016 .
</item 8>

<item 9>
Summer of '42
2008 ( hide ) Films directed by Robert Mulligan Fear Strikes Out ( 1957 ) The Rat Race ( 1960 ) The Great Impostor ( 1961 ) Come September ( 1961 ) The Spiral
Road ( 1962 ) To Kill a Mockingbird ( 1962 ) Love with the Proper Stranger ( 1963 ) Baby the Rain Must Fall ( 1965 ) Inside Daisy Clover ( 1965 ) Up the Down
Staircase ( 1967 ) The Stalking Moon ( 1968 ) The Pursuit of Happiness ( 1971 ) Summer of ' 42 ( 1971 ) The Other ( 1972 ) The Nickel Ride ( 1974 )
Bloodbrothers ( 1978 ) Same Time , Next Year ( 1978 ) Kiss Me Goodbye ( 1982 ) Clara 's Heart ( 1988 ) The Man in the Moon ( 1991 ) Retrieved from ``
https://en.wikipedia.org/w/index.
</item 9>

<item 10>
Summer of '42
Though a pop culture phenomenon in the first half of the 1970s , the novelization went out of print and slipped into obscurity throughout the next two decades
until a Broadway adaptation in 2001 brought it back into the public light and prompted Barnes & Noble to acquire the publishing rights to the book . Contents (
hide ) 1 Plot 2 Cast 3 Production 4 Factual basis 5 Reception and awards 6 Sequel 7 Soundtrack 8 Cultural impact 8.1 Music 8.2 Film and television 8.3 Remakes
8.4 Off - Broadway musical 8.5 Alternate sequel 9 See also 10 References 11 External links Plot ( edit ) The film opens with a series of still photographs
appearing over melancholic music , representing the abstract memories of the unseen Herman Raucher , now a middle - aged man . We then hear Raucher recalling
the summer he spent on the island in 1942 . The film flashes back to a day that then 15 - year - old `` Hermie '' and his friends -- jock Oscy and introverted
nerd Benjie -- spent playing on the beach .
</item 10>
=== END ITEM id=aeca845e958eb1b3 ===

=== ITEM id=f93a44d1a0c86956 ===
Gold sentences and facts:
Sentence 0: Christopher Edward Nolan ( ; born 30 July 1970) is an English-American film director, producer, and screenwriter.
  Fact 0.0: Christopher Edward Nolan was born 30 July 1970
  Fact 0.1: Christopher Edward Nolan is English-American
  Fact 0.2: Christopher Edward Nolan is a film director
  Fact 0.3: Christopher Edward Nolan is a producer
  Fact 0.4: Christopher Edward Nolan is a screenwriter
Sentence 1: Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.
  Fact 1.0: Paul Joseph Schrader was born July 22, 1946
  Fact 1.1: Paul Joseph Schrader is an American screenwriter
  Fact 1.2: Paul Joseph Schrader is a film director
  Fact 1.3: Paul Joseph Schrader is a film critic

Retrieved items:
<item 1>
Blue Collar (film)
Blue Collar is a 1978 American crime drama film directed by Paul Schrader, in his directorial debut.

 It was written by Schrader and his brother Leonard, and stars Richard Pryor, Harvey Keitel and Yaphet Kotto.
</item 1>

<item 2>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 2>

<item 3>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 3>

<item 4>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 4>

<item 5>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 5>

<item 6>
The Walker
The Walker is a 2007 American-British drama film written and directed by Paul Schrader.

 It is an independent production and is the latest installment in Schrader's "night workers" series of films, starting with "Taxi Driver" in 1976, followed by
"American Gigolo" in 1980 and "Light Sleeper" in 1992.
</item 6>

<item 7>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 7>

<item 8>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 8>

<item 9>
John Bailey (cinematographer)
John Ira Bailey, A.S.C. (born August 10, 1942) is an American cinematographer and film director best known for his collaborations with directors Paul Schrader,
Lawrence Kasdan, Michael Apted, and Ken Kwapis.

 In August 2017, Bailey was elected President of the Academy of Motion Picture Arts and Sciences for a four-year term.
</item 9>

<item 10>
Steve McQueen (director)
Steven Rodney "Steve" McQueen (born 9 October 1969) is an English film director, producer, screenwriter, and video artist.

 For his 2013 film, "12 Years a Slave", a historical drama adaptation of an 1853 slave narrative memoir, he won an Academy Award, BAFTA Award for Best Film, and
Golden Globe Award for Best Motion Picture – Drama, as a producer, and he also received the award for Best Director from the New York Film Critics Circle.

 McQueen is the first black filmmaker to win an Academy Award for Best Picture.

 McQueen is known for his collaborations with actor Michael Fassbender, who has starred in all three of McQueen's feature films as of 2014.

 McQueen's other feature films are "Hunger" (2008), a historical drama about the 1981 Irish hunger strike, and "Shame" (2011), a drama about an executive
struggling with sex addiction.
</item 10>

<item 11>
Ian Schneider
Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
</item 11>

<item 12>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 12>

<item 13>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 13>

<item 14>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 14>

<item 15>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 15>

<item 16>
David Fincher
David Andrew Leo Fincher (born August 28, 1962) is an American director and producer, notably for films, television series and music videos.

 He was nominated for the Academy Award for Best Director for "The Curious Case of Benjamin Button" (2008) and "The Social Network" (2010).

 For the latter, he won the Golden Globe Award for Best Director and the BAFTA Award for Best Direction.
</item 16>

<item 17>
Christopher Nolan
Christopher Edward Nolan ( ; born 30 July 1970) is an English-American film director, producer, and screenwriter.

 He is one of the highest-grossing directors in history, and among the most successful and acclaimed filmmakers of the 21st century.
</item 17>

<item 18>
Ridley Scott
Sir Ridley Scott (born 30 November 1937) is an English film director and producer.

 Following his commercial breakthrough with the science-fiction horror film "Alien" (1979), his best known works include the neo-noir dystopian science fiction
film "Blade Runner" (1982), historical drama and Best Picture Oscar winner "Gladiator" (2000), and science fiction film "The Martian" (2015).
</item 18>

<item 19>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 19>

<item 20>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 20>
=== END ITEM id=f93a44d1a0c86956 ===

=== ITEM id=33e01817f2b436b1 ===
Gold sentences and facts:
Sentence 0: The song relates to both the Old and New Testaments . The verses reflect the Israelites ' escape out of Egypt as found in Exodus 14 . The chorus refers to healing : see John 5 : 4 , `` For an angel went down at a certain season into the pool , and troubled the water : whosoever then first after the troubling of the water stepped in was made whole of whatsoever disease he had . ''
  Fact 0.0: The song relates to both the Old Testament and the New Testament.
  Fact 0.1: The verses of the song reflect the Israelites' escape out of Egypt as found in Exodus 14.
  Fact 0.2: The chorus of the song refers to healing.
  Fact 0.3: The chorus refers to John 5:4.
  Fact 0.4: John 5:4 says an angel went down at a certain season into the pool and troubled the water.
  Fact 0.5: John 5:4 says whoever first stepped into the pool after the water was troubled was made whole of whatever disease he had.

Retrieved items:
<item 1>
Wade in the Water
1925 Record label Paramount Records Artist Sunset Four Jubilee Singers Genre Negro spiritual `` Wade in the Water '' ( Roud 5439 ) is the name of a Negro
spiritual first published in New Jubilee Songs as Sung by the Fisk Jubilee Singers ( 1901 ) by John Wesley Work II and his brother , Frederick J. Work ( see
Fisk Jubilee Singers ) . It is associated with the songs of the Underground Railroad . Wade in the water Wade in the water , children Wade in the water God 's
gon na trouble the water Contents ( hide ) 1 Meaning 2 In popular culture 3 Selective list of recordings 4 References 4.1 Sources 5 External links Meaning (
edit ) The song relates to both the Old and New Testaments . The verses reflect the Israelites ' escape out of Egypt as found in Exodus 14 . The chorus refers
to healing : see John 5 : 4 , `` For an angel went down at a certain season into the pool , and troubled the water : whosoever then first after the troubling of
the water stepped in was made whole of whatsoever disease he had . ''
</item 1>

<item 2>
Wade in the Water
Peace and Happiness ( 1969 ) CCS ( 1970 ) Alex Harvey , with Rock Workshop ( 1971 ) Peter Herbolzheimer with Rhythm Combination & Brass ( 1972 ) Ellen McIlwain
Honkey Tonk Angel ( Polydor , 1972 ) Fine Young Cannibals , B - side to Blue ( 1985 ) Tony ! Toni ! Toné ! 's song `` Little Walter '' ( Who ? , 1988 ) includes
the chorus of `` Wade in the Water '' with the altered lyrics `` Hey , Little Walter ... Hey , Little Walter , listen ... Hey , Little Walter ... Somethin 's
gon na getcha , Little Walter '' Eva Cassidy ( 1997 ) Make - up Wade in the Water 7 '' ( 1997 ) Chanticleer , recorded in `` Reflections ( An Anniversary
Celebration ) '' ( 1997 ) and `` A Portrait '' ( 2005 ) Mary Mary Thankful ( 2000 ) Moses Hogan Moses Hogan Singers : Choral Series ( 2002 ) Marc Broussard 's
song `` Home '' ( Carenco ,
</item 2>

<item 3>
Wade in the Water
Toni ! Toné ! hit `` Little Walter '' . The version by Golden Gate Quartet also appears on the compilation album Nick Cave - Roots & Collaborations ( 2009 ) ,
establishing the song as one of the musical sources that have inspired the Australian artist . The band Half Man Half Biscuit parody the song in `` Took Problem
Chimp To Ideal Home Show '' on their 2008 album CSI : Ambleside , with the chorus `` wade in the watertube '' . Wade in the Water , Children is a 2008 American
documentary film directed and produced by Elizabeth Wood and Gabriel Nussbaum . It was filmed by a group of 8th grade students at the first school to reopen in
New Orleans in the aftermath of Hurricane Katrina . The film offers a shockingly intimate look into life as a child in the ruined city . The film was praised as
`` scalding stuff '' by Newsday , and won the audience award at the New Orleans International Human Rights Film Festival . Wade in the Water is the title of a
historical fiction novel by American author Michael Stephan Oates .
</item 3>

<item 4>
Wade in the Water
Encyclopedia of Great Popular Song Recordings . Rowman & Littlefield Publishers . p. 387 . ISBN 978 - 1 - 4422 - 5449 - 7 . Jump up ^ `` Wade in De Water '' .
Archived from the original on July 9 , 2008 . Retrieved January 11 , 2008 . Jump up ^ `` Archived copy '' . Archived from the original on 2008 - 07 - 24 .
Retrieved 2008 - 08 - 18 . Jump up ^ `` Pathways to Freedom Secrets : Signs and Symbols Music '' . Pathways.thinkport.org . Retrieved 2016 - 09 - 29 . Jump up ^
Robert Pruter ( 1992 ) . Chicago Soul . University of Illinois Press . p. 125 . ISBN 978 - 0 - 252 - 06259 - 9 . Jump up ^ `` Wade in the Water : A Must See
Film : Boston Globe '' . Wadeinthewater.com . Retrieved 2016 - 09 - 29 .
</item 4>

<item 5>
Wade in the Water
The story follows the lives of three characters before , during , and after the great Johnstown Flood of 1889 . Selective list of recordings ( edit ) This
section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed
. ( February 2017 ) ( Learn how and when to remove this template message ) The first commercially recorded version of the song was released by Paramount Records
( sung by Sunset Four Jubilee Singers in 1925 ) , as `` Good News Chariot 's Coming and Wade in the Water '' .
</item 5>

<item 6>
Wade in the Water
2004 ) includes the chorus of `` Wade in the Water '' with the altered lyrics `` Straight from the Water , Straight from the water , children '' IIIrd Tyme Out
( The Best Durn Ride ) ( 2004 ) Mavis Staples ( Live : Hope at the Hideout ) ( 2008 ) J. Boykin ( Jesus Loves Me ) ( 2009 ) John Boutte , recorded for the film
Wade in the Water , Children ( see above ) Patty Griffin Downtown Church ( 2010 ) Cerys Matthews - `` Explorer '' ( 2011 ) Tedeschi Trucks Band Everybody 's
Talkin ' ( 2012 ) Aleksander Vinter sampled the first verse in a song of the same title ( 2012 ) Tina Savage The Son and the Soul ( 2013 ) Jamie N Commons
Spotify Sessions ( Jamie N Commons EP ) ( 2013 ) Frances Madden ( 2014 ) Sirena : the Sirens Out of the Blue ( 2014 ) PJ Harvey as an intro to `` River
Anacostia '' ( 2016 ) References ( edit ) ^ Jump up to : Steve Sullivan ( 17 May 2017 ) .
</item 6>

<item 7>
Wade in the Water
Many Internet sources and popular books claim that songs such as `` Wade in the Water '' contained explicit instructions to fugitive slaves on how to avoid
capture and the route to take to successfully make their way to freedom . An example of this is cited in the book Pathways to Freedom : Maryland & the
Underground Railroad . The book explains how Harriet Tubman used the song `` Wade in the Water '' to tell escaping slaves to get off the trail and into the
water to make sure that the dogs employed by slavers lost their trail . In popular culture ( edit ) One version of the song performed by The Staple Singers
became a part of the civil rights movement in the US . `` Wade in the Water '' was a popular instrumental hit in 1966 for the Ramsey Lewis Trio , which prompted
further instrumental recordings by Herb Alpert and the Tijuana Brass , and Billy Preston ( both 1967 ) . The melody was used for the 1988 Tony ! Toni ! Toné !
hit `` Little Walter '' .
</item 7>

<item 8>
Wade in the Water
Wade in the Water - wikipedia Wade in the Water Jump to : navigation , search This article is about the song . For the album by Ramsey Lewis , see Wade in the
Water ( album ) . This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( September 2016 ) ( Learn how and when to remove this template message ) `` Wade in the Water '' American
folk song Native language ( s ) English First publication New Jubilee Songs as Sung by the Fisk Jubilee Singers ( 1901 ) Catalogue ( s ) Roud 5439 Notable
performer ( s ) The Staple Singers , Ramsey Lewis ; etc . First released recording Title of the recording `` Good News Chariot 's Coming and Wade in the Water
'' Released ca .
</item 8>

<item 9>
Wade in the Water
Retrieved 2016 - 09 - 29 . Jump up ^ `` Wade in the Water , Children ( DVD ) Elizabeth Wood , Gabriel Nussbaum '' . IndiePix Films . Retrieved 2016 - 09 - 29 .
Jump up ^ William Edward Burghardt Du Bois ( 1925 ) . Crisis . Crisis Publishing Company . Jump up ^ Robert M. Marovich ( 15 March 2015 ) . A City Called Heaven
: Chicago and the Birth of Gospel Music . University of Illinois Press . p. 135 . ISBN 978 - 0 - 252 - 09708 - 9 . Sources ( edit ) Waltz , Robert B ; David G.
Engle . `` Wade In The Water '' . The Traditional Ballad Index : An Annotated Bibliography of the Folk Songs of the English - Speaking World . Hosted by
California State University , Fresno , Folklore , 2007 . Further reading Jones , Arthur C. ( 2005 ) . Wade in the water : the wisdom of the spirituals ( 3rd ed
. ) .
</item 9>

<item 10>
Wade in the Water
: Anchor Books . p. 126 . ISBN 0307790568 . External links ( edit ) Lyrics at Negrospirituals.org MIDI at Gospelsonglyrics.org Lyrics of this song at
MetroLyrics Retrieved from `` https://en.wikipedia.org/w/index.php?title=Wade_in_the_Water&oldid=833167717 '' Categories : American folk songs Bob Dylan songs
African - American spiritual songs Eva Cassidy songs 1966 singles 1967 singles Year of song unknown Songs based on American history Hidden categories : Articles
needing additional references from September 2016 All articles needing additional references All articles with specifically marked weasel - worded phrases
Articles with specifically marked weasel - worded phrases from November 2015 Articles needing additional references from February 2017 Talk Contents About
Wikipedia Deutsch Italiano Edit links This page was last edited on 30 March 2018 , at 01 : 17 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>
=== END ITEM id=33e01817f2b436b1 ===

=== ITEM id=6f6be31582d4d3ec ===
Gold sentences and facts:
Sentence 0:  The women's events are the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park; the Roxy Pro at Sunset Beach; and the Billabong Pro Maui at Honolua Bay, Maui.
  Fact 0.0: The women's events include the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park.
  Fact 0.1: The women's events include the Roxy Pro at Sunset Beach.
  Fact 0.2: The women's events include the Billabong Pro Maui at Honolua Bay, Maui.
Sentence 1: Haleʻ iwa is a North Shore community and census-designated place (CDP) in the Waialua District of the island of Oʻ ahu, City and County of Honolulu.
  Fact 1.0: Haleʻiwa is a North Shore community.
  Fact 1.1: Haleʻiwa is a census-designated place (CDP).
  Fact 1.2: Haleʻiwa is in the Waialua District of the island of Oʻahu.
  Fact 1.3: Haleʻiwa is in the City and County of Honolulu.

Retrieved items:
<item 1>
The 2011 Pan American Games in Guadalajara involved about 6,000 athletes from 42 nations; Toronto hosted the 2015 edition across 18 Golden Horseshoe
communities. Port Moresby’s 2015 Pacific Games featured Kiribati, Australia’s debut, and events including basketball, football and powerlifting. Papua New
Guinea dominated women’s powerlifting; Nauru led the men’s, while Tuvalu earned its first Pacific Games gold. Vanuatu
</item 1>

<item 2>
Santa Barbara International Marathon
The Santa Barbara International Marathon and Half Marathon is an annual race that takes place in Goleta, California and Santa Barbara, California.

 The inaugural race was on December 6, 2009.

 For the last five years the Santa Barbara City College has been the official host for the finish line and general operations.

 Rusty and June Snow are the co-directors of the race with Dan Campbell as the technical director.

 The Snow's moved from the East Coast and wanted to bring a marathon to Santa Barbara.

 After a few years of getting the race approved and organized it was finally set to happen in 2009, Rusty Snow states, “I learned to be stubborn from running
marathons.”

 The Santa Barbara International Marathon course serves as a Boston Marathon qualifier.
</item 2>

<item 3>
Ocean City Open
The Ocean City Open is a defunct tennis tournament that was played on the Grand Prix tennis circuit in 1977.

 The event was held in Ocean City, Maryland.

 Vitas Gerulaitis won the singles title while Alex Metreveli and Bill Scanlon partnered to win the doubles title.
</item 3>

<item 4>
Andy Irons
Philip Andrew Irons (July 24, 1978November 2, 2010) was an American professional surfer.

 Irons learned to surf on the dangerous and shallow reefs of the North Shore in Kauai, Hawaii.

 Over the course of his professional career, he won three world titles (2002, 2003, 2004), three Quiksilver Pro France titles (2003, 2004, 2005), two Rip Curl
Pro Search titles (2006 and 2007) and 20 elite tour victories including the Vans Triple Crown of Surfing four times from 2002-2006.

 On September 3, 2010 he won the Billabong Pro Teahupoo in Tahiti.

 He and his family hosted the Annual Irons Brothers Pinetrees Classic, a contest for youngsters.

 The Governor of Hawaii declared February 13 forever "Andy Irons Day".

 He is the only surfer to have won a title at every venue on the ASP calendar.
</item 4>

<item 5>
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 5>

<item 6>
Women's football at the 2015 Pacific Games
The 2015 Pacific Games women's football tournament was the 4th edition of the Pacific Games women's football tournament.

 The women's football tournament was held in Port Moresby, Papua New Guinea between 6–16 July 2015 as part of the 2015 Pacific Games.

 The tournament was open to full women's national teams (unlike the men's tournament, which was age-restricted).
</item 6>

<item 7>
Hellfest was a socially conscious U.S. hardcore festival known for barrier-free stage diving; canceled in 2005, it sparked refund lawsuits. CZW, founded in
1999, became a leading American ultraviolent wrestling promotion. Essence Festival, launched in 1995, celebrates Black music and culture, mainly in New Orleans.
Australia’s Easter Offshore Festival ran near Torquay through 2001. Newfoundland’s Atlantis Prize honors album artistry. Saint Nicholas Day gift-giving
</item 7>

<item 8>
2012 Monterrey Open
The 2012 Monterrey Open was a women's tennis tournament played on outdoor hard courts.

 It was the 4th edition of the Monterrey Open and was an International tournament on the 2012 WTA Tour.

 It took place at the Sierra Madre Tennis Club in Monterrey, Mexico, from 20 to 26 February.

 Tímea Babos won the singles title.
</item 8>

<item 9>
The material surveys international Games, athletes, teams and sports history. Guadalajara’s 2011 Pan American Games hosted 6,000 athletes from 42 nations;
Toronto’s 2015 Games involved 18 communities. At the 2015 Pacific Games, Papua New Guinea led women’s powerlifting, Nauru men’s, Tuvalu won its first gold, and
Nicolas N’Godrela claimed three tennis golds. Other highlights include Iona’s MAAC success, NHL
</item 9>

<item 10>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 10>

<item 11>
World Match Racing Tour
The World Match Racing Tour is an annual match racing tour and World Championship in the match racing event of sailing.

 The World Match Racing Tour has "special event"-status from the International Sailing Federation.

 The Tour awards over US$1.5 million in prize money, with points awarded at each event culminating in the crowning of the ISAF Match Racing World Champion.

 A US$500,000 overall prize pool for the Championship is now on offer.
</item 11>

<item 12>
Dana Brown
Dana Brown (born December 11, 1959 in Dana Point, California) is an American surfer and filmmaker, and is the oldest son of filmmaker Bruce Brown.

 His films include "The Endless Summer Revisited" (2000) which is made up of unused footage from "The Endless Summer" (1964) and "The Endless Summer II" (1994),
as well as some original interviews with the stars of those films.

 His first all-original film was "Step Into Liquid" (2003) followed by a documentary on the Baja 1000 titled "Dust to Glory" (2005).

 In 2009, he debuted a new film called "Highwater" during the 100th anniversary of the Santa Monica Pier; the film follows life on the North Shore and the
surfers who compete in the Vans Triple Crown of Surfing.

 In 2014, the movie "On Any Sunday, The Next Chapter" continues the saga of motocross documentaries which began with the 1972 Academy Award for Documentary
Feature nominated film "On Any Sunday" (1971).
</item 12>

<item 13>
1978 World Championship Tennis Finals
The 1978 World Championship Tennis Finals was a men's tennis tournament played on indoor carpet courts.

 It was the 8th edition of the WCT Finals and was part of the 1978 Colgate-Palmolive Grand Prix, as the World Championship Tennis and the Grand Prix circuits
were now combined.

 It was played at the Moody Coliseum in Dallas, Texas in the United States and was held from May 9 through May 14, 1978.

 Third-seeded Vitas Gerulaitis won the title and $100,000 first-prize money.
</item 13>

<item 14>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 14>

<item 15>
1981 Pepsi Grand Slam
The 1981 Pepsi Grand Slam was a men's tennis tournament played on outdoor clay courts in Boca Raton, Florida, USA The event was part of the 1981 Volvo Grand
Prix circuit.

 It was the sixth edition of the tournament and was held from February 14 through February 15, 1981.

 Four–time winner and defending champion Björn Borg withdrew a day before the tournament began after coming down with the flu.

 He was replaced by Vitas Gerulaitis.

 John McEnroe won the singles title and $150,000 first prize money.
</item 15>

<item 16>
Reef Hawaiian Pro
The Reef Hawaiian Pro is a surfing event held annually on the North Shore, Oahu, Hawaii.

 It is currently the first leg of the Triple Crown of Surfing.

 Surfers compete for a share of $135,000 (men) or $35,000 (women) prize money.

 Since it carries a 6-star rating, the event is critical for those who want to qualify for the ASP World Tour.
</item 16>

<item 17>
Triple Crown of Surfing
The Vans Triple Crown of Surfing is a Hawaiian specialty series of professional surfing events, offering three events to men and three events to women.

 For the men, those events are the Reef Hawaiian Pro at Haleiwa Ali'i Beach Park; the O'Neill World Cup of Surfing at Sunset Beach; and the Billabong Pipeline
Masters at the Banzai Pipeline.

 The women's events are the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park; the Roxy Pro at Sunset Beach; and the Billabong Pro Maui at Honolua Bay, Maui.
</item 17>

<item 18>
1999 Croatian Bol Ladies Open – Doubles
The 1999 Croatian Bol Ladies Open – Doubles was the doubles event of the sixth edition of the Croatian Bol Ladies Open, a WTA Tier IV tournament and the most
prestigious women's tennis tournament held in Croatia.

 Laura Montalvo and Paola Suárez were the defending champions, Montalvo having won the last three doubles competitions in Bol, but neither competed this year.
</item 18>

<item 19>
The 2001–02 Volvo Ocean Race was the event’s eighth edition and first under Volvo sponsorship and its new name. Stopovers in Germany, France and Sweden and a
revised points system aimed to keep competition close through the final leg. Volvo models described include the S40 (1995–2012), S90 (since 2016), C30
(2006–13), 850 (1991–96) and S70 (1996–2000); the V50 is
</item 19>

<item 20>
The collection surveys football cups, national teams, clubs and collegiate leagues, plus surfing and baseball events and the European Environment Agency.
Highlights include the 92-club English EFL Cup; Trinidad and Tobago’s First Citizens Cup; East Asian men’s and women’s championships; the FIFA Women’s World
Cup; and histories of women’s teams from Gambia, Togo and Australia. It also covers Nordic women’s championships, the 1929–30 Home Championship, Real Sociedad
and its
</item 20>
=== END ITEM id=6f6be31582d4d3ec ===
