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

=== ITEM id=602abb7904707899 ===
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
Batman: Arkham City
At a press conference held by Bruce Wayne to declare his opposition to Arkham City, TYGER mercenaries arrest and imprison him in Arkham City. Hugo Strange
discloses his knowledge of Wayne's dual identity as Batman before releasing him into the prison's criminal populace. While Strange prepares to commence
"Protocol 10", Wayne obtains his equipment via airdrop from Alfred Pennyworth, allowing him to become Batman. He first saves Catwoman from being executed by
Two-Face, who hopes to gain respect by murdering her. After Joker attempts to assassinate Catwoman, Batman tracks him to his hideout in the Sionis Steelmill,
believing Joker may know the truth behind Protocol 10.There, Batman learns that the unstable properties of the Titan formula are mutating in Joker's blood,
gradually killing him. Joker captures Batman and performs a blood transfusion on him, infecting him with the same fatal disease. Joker also reveals that Gotham
hospitals have been poisoned with his infected blood. Desperate to save himself and innocent citizens, Batman seeks out Mr. Freeze, who had been developing a
cure but has since been kidnapped by the Penguin.
</item 1>

<item 2>
Batman: Under the Red Hood
Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video.
It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne /
Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul,
and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
</item 2>

<item 3>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 3>

<item 4>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 4>

<item 5>
Batman: Arkham
Set one year after the events of Arkham City, Arkham Knight sees Batman facing Scarecrow along with the mysterious Arkham Knight (and his militia), who have
seized control of Gotham in a plan to destroy Batman, both physically and mentally, as well as the city.
</item 5>

<item 6>
Nothing Suits Me Like a Suit
"Nothing Suits Me Like a Suit" is a song performed by Neil Patrick Harris and the cast of the comedy series "How I Met Your Mother" from the 100th episode
"Girls Versus Suits". Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing the song.
</item 6>

<item 7>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 7>

<item 8>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 8>

<item 9>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 9>

<item 10>
Batman (Terry McGinnis)
However, as the Justice League Unlimited episode ``Epilogue ''reveals, Terry ultimately grows into full acceptance of his role as Batman, and somewhere along
the line discloses his secret to Dana. Despite knowing his secret, Dana shows to have accepted his double life and is willing to be with him, even if her safety
is threatened. She is also frustrated with the fact that they have been dating for years and have not married. Although it takes him some time to get over his
fears for her safety in the event that his identity is ever compromised, the episode ends with Terry planning to propose to her.
</item 10>
=== END ITEM id=602abb7904707899 ===
