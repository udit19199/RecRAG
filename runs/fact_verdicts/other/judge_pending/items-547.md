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

This file has 3 items.

=== ITEM id=ace44932cc900179 ===
Gold sentences and facts:
Sentence 0: Baghdad ER is a documentary released by HBO on May 21, 2006.
  Fact 0.0: Baghdad ER is a documentary.
  Fact 0.1: Baghdad ER was released by HBO.
  Fact 0.2: Baghdad ER was released on May 21, 2006.
Sentence 1: Olympia is a 1938 German documentary film written, directed and produced by Leni Riefenstahl, documenting the 1936 Summer Olympics, held in the Olympic Stadium in Berlin, Germany.
  Fact 1.0: Olympia is a documentary film.
  Fact 1.1: Olympia was released in 1938.
  Fact 1.2: Olympia is a German film.
  Fact 1.3: Olympia was written by Leni Riefenstahl.
  Fact 1.4: Olympia was directed by Leni Riefenstahl.
  Fact 1.5: Olympia was produced by Leni Riefenstahl.
  Fact 1.6: Olympia documents the 1936 Summer Olympics.
  Fact 1.7: The 1936 Summer Olympics were held in the Olympic Stadium in Berlin, Germany.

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
Shamal Sabri
He has proven himself over and over as an important player in Kurdistan's developing film industry and eventually earned the position of Artistic Director of
Duhok IFF in 2016.

 Shamal is the head of submission committee for films representing Iraq in the Asia Pacific Screen Awards.
</item 2>

<item 3>
A broad film, television, documentary, and industry collection spans silent-era cinema through 2010, covering action, comedy, drama, horror, musicals, noir, and
more. Highlights include *The Razor’s Edge*, *The Little Foxes*, *Die Hard*, *Unbreakable*, *Signs*, *The Straight Story*, *West Side Story*, and *Rogue One*.
Documentaries address music, war, politics, disability, and culture. Profiles feature Bruce Willis, David
</item 3>

<item 4>
The entries cover diverse films and careers: crime drama *Deadfall* and its *Arsenal* follow-up; *Rogue One*’s rebels stealing Death Star plans; Mel Gibson,
Nicolas Cage, James Garner and Tom Cruise filmographies; Everest disaster drama *Everest*; integration-themed sports films *Remember the Titans* and *McFarland,
USA*; acclaimed *True Grit* and *The Hurt Locker*; espionage film *The Ipcress File*; Vietnam
</item 4>

<item 5>
OP Eiga
OP Eiga (オーピー映画 ) , also known as Ōkura Eiga (大蔵映画 ) is the largest and one of the oldest independent Japanese studios which produce and distribute pink films.
Along with Shintōhō Eiga, Kantō, Million Film, and Kōji Wakamatsu's production studio, Ōkura was one of the most influential studios on the pink film genre.

 Among the many notable pink films released by the studio are Satoru Kobayashi's "Flesh Market" (1962), the first film in the pink film genre.
</item 5>

<item 6>
Anatomy (film)
Anatomy (German: "Anatomie" ) is a 2000 German horror film written and directed by Stefan Ruzowitzky that stars Franka Potente.

 A sequel, "Anatomy 2" ("Anatomie 2") was released in 2003.

 The film was a box-office success in Germany, and Columbia Pictures released the film's English-dubbed version in the United States theatrically.
</item 6>

<item 7>
Sarajevo (1940 French film)
Sarajevo (French:De Mayerling à Sarajevo) is a 1940 French historical film directed by Max Ophüls and starring Edwige Feuillère, John Lodge and Aimé Clariond.

 Beginning in the aftermath of the Mayerling Incident the film portrays the love affair and marriage between Archduke Franz Ferdinand of Austria and Sophie,
Duchess of Hohenberg, leading up to their eventual assassination in 1914 in events that triggered the First World War.

 The film was not a commercial or critical success.

 Following the German occupation of France the film was banned, and Ophüls fled into exile for the second time.
</item 7>

<item 8>
The entries cover documentaries on Boston hardcore (All Ages, 2012), punk (Punk’s Not Dead, 2007; American Hardcore, 2006), bipolar disorder, artistic aging,
slavery, archaeology, bookstores, and Charles Bukowski; plus Barbara Hammer’s autobiographical Tender Fictions. Fiction films include Bakshi’s acclaimed X-rated
Heavy Traffic, Heavyweights, several American Pie and Bring It On sequels, Schrader’s Hardcore, Blue Collar, and The
</item 8>

<item 9>
The entries highlight acclaimed Israeli cinema: *The Band’s Visit* (2007), directed by Eran Kolirin, and *Hunting Elephants* (2013), Reshef Levi’s crime comedy
starring Sasson Gabai, Moni Moshonov and Patrick Stewart. *Yana’s Friends* (1999) won 10 Ophir Awards and Karlovy Vary’s Crystal Globe. Joseph Cedar won Cannes’
2011 screenplay prize for *Footnote
</item 9>

<item 10>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 10>

<item 11>
Baghdad ER
Baghdad ER is a documentary released by HBO on May 21, 2006.

 It shows the Iraq war from the perspective of a military hospital in Baghdad.

 It has some relatively disturbing scenes in it (e.g. amputations), therefore the U.S. Army is officially warning that military personnel watching it could
experience symptoms of post-traumatic stress disorder (PTSD).
</item 11>

<item 12>
The entries cover international cinema from silent films through the 1960s, including works about Verdi, Zola and Lucrezia Borgia, and films by Jacques Feyder,
Max Ophüls and Mauritz Stiller. Later highlights include John Steiner’s Italian genre films; Ruggero Deodato’s disputed role directing *Hercules, Prisoner of
Evil* and controversial *Cannibal Holocaust*; Stefan Ruzowitzky’s Oscar-winning *The Counterfeit
</item 12>

<item 13>
Baghdad Jewish Arabic
Baghdad Jewish Arabic is the Arabic dialect spoken by the Jews of Baghdad and other towns of Southern Iraq.

 This dialect differs from the dialect spoken by the Jews in Northern Iraq, such as Mosul and 'Ana.

 The Baghdadi and Northern dialects may be regarded as subvarieties of Judeo-Iraqi Arabic.

 As with most Judeo-Arab communities, there are likely to be few, if any, speakers of the Judeo-Iraqi Arabic dialects who still reside within Iraq.

 Rather these dialects have been maintained or are facing critical endangerment within respective Judeo-Iraqi diasporas, namely those of Israel and the United
States.

 In 2014, the film "Farewell Baghdad" (Arabic: مطير الحمام; Hebrew: מפריח היונים, lit.

 "The Dove Flyer"), which is performed mostly in Jewish Baghdadi Arabic dialect, became the first film to be almost completely performed in Judeo-Iraqi Arabic.
</item 13>

<item 14>
The entries cover films across action, comedy, romance, horror, and drama. Bruce Willis stars in titles including *Last Man Standing* (a credited *Yojimbo*
remake), *Unbreakable*, *Signs*, and *Die Hard with a Vengeance*. Shyamalan’s *Signs* explores faith and alien encounters; *Unbreakable* launches a superhero
trilogy. Other highlights include *The Whole Nine Yards*, *Striking Distance*, *Mercury Rising
</item 14>

<item 15>
The entries survey international cinema from silent films to the 1960s, including biographies of composers Giuseppe Verdi and author Émile Zola; several films
about Lucrezia Borgia; and works by Jacques Feyder and Max Ophüls. Ophüls’s films span romantic, historical, and psychological drama, while his son Marcel made
the documentary *The Sorrow and the Pity* about French collaboration during World War II. Other highlights include *The Earrings of
</item 15>

<item 16>
The entries cover a wide range of screen works and related subjects: kaiju films including Godzilla: Final Wars, Rebirth of Mothra, and King Kong Escapes;
musicals and romances such as West Side Story, Moonstruck, and Summer Holiday; horror classics including Night of the Living Dead, The Entity, and The Rocky
Horror Picture Show; and dramas such as Lovelace and Rocky V. They also include TV series and films, the interactive game Tender Loving Care,
</item 16>

<item 17>
List of accolades received by The Hurt Locker
"The Hurt Locker" is a 2009 Iraq War film written by Mark Boal and directed by Kathryn Bigelow.

 The film premiered on September 4, 2008 at the 65th Venice International Film Festival, where it competed with "The Wrestler" for the Golden Lion award.

 It was released in Italy by Warner Bros.

 Pictures on October 10, 2008.

 Following a showing at the 33rd Toronto International Film Festival, Summit Entertainment picked the film up for distribution in the United States.

 "The Hurt Locker" was released in the United States on June 26, 2009, with a limited release at four theaters in Los Angeles and New York City.

 The film grossed over $145,000 on its opening weekend, averaging around $36,000 per theater.

 The following weekend, beginning July 3, the film grossed over $131,000 at nine theaters.

 It held the highest per-screen average of any movie playing theatrically in the United States for the first two weeks of its release, gradually moving into the
top 20 chart.

 Summit Entertainment then released "The Hurt Locker" to more screens.
</item 17>

<item 18>
The entries survey documentaries, films, TV, and film-related concepts: Los Angeles hip-hop, Aboriginal country music, Latin American politics, oceans, nerd
culture, Iraqi life and war, Bougainville, education, disability, poetry, surfing, and family relationships. Featured works include *Gasland*, *Baghdad ER*,
*War/Dance*, *First Life*, and *The Coconut Revolution*. Several received major awards or nominations. The material also profiles filmmaker Wayne Coles-Janess
and defines
</item 18>

<item 19>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 19>

<item 20>
Matthew O'Neill (filmmaker)
Matthew O'Neill is a documentary filmmaker best known for his work on the HBO film "Baghdad ER", for which he and co-creator Jon Alpert won three Emmy Awards.
</item 20>
=== END ITEM id=ace44932cc900179 ===

=== ITEM id=2a7b8fc935b432b8 ===
Gold sentences and facts:
Sentence 0: Name Type Notes Anthropomorphism Form of personification that applies human - like characteristics to animals and objects The Adventures of Pinocchio by Carlo Collodi or the Cheshire Cat of Alice 's Adventures in Wonderland by Lewis Carroll Hamartia The character flaw of an initially rich and powerful hero that leads to his tragic downfall . This is also referred to as the tragic flaw . Oedipus kills his own father because he does n't understand his true parentage . Pathetic fallacy Reflecting a character 's ( usually the protagonist ) mood in the atmosphere or inanimate objects . Related to anthropomorphism and projection For example , the storm in William Shakespeare 's King Lear , which mirrors Lear 's mental deterioration . Personification Using comparative metaphors and similes to give living characteristics to abstract concepts and non-human entities Taken from Act I , Scene II of Romeo and Juliet : `` When well - appareled April on the heel / Of limping winter treads . ''
  Fact 0.0: Anthropomorphism is a form of personification that applies human-like characteristics to animals and objects.
  Fact 0.1: The Adventures of Pinocchio by Carlo Collodi is an example of anthropomorphism.
  Fact 0.2: The Cheshire Cat of Alice's Adventures in Wonderland by Lewis Carroll is an example of anthropomorphism.
  Fact 0.3: Hamartia is the character flaw of an initially rich and powerful hero that leads to his tragic downfall.
  Fact 0.4: Hamartia is also referred to as the tragic flaw.
  Fact 0.5: Oedipus kills his own father because he does not understand his true parentage.
  Fact 0.6: Pathetic fallacy reflects a character's, usually the protagonist's, mood in the atmosphere or inanimate objects.
  Fact 0.7: Pathetic fallacy is related to anthropomorphism and projection.
  Fact 0.8: The storm in William Shakespeare's King Lear is an example of pathetic fallacy.
  Fact 0.9: The storm in King Lear mirrors Lear's mental deterioration.
  Fact 0.10: Personification uses comparative metaphors and similes to give living characteristics to abstract concepts and non-human entities.
  Fact 0.11: Taken from Act I, Scene II of Romeo and Juliet: "When well-appareled April on the heel / Of limping winter treads."

Retrieved items:
<item 1>
List of narrative techniques
List of narrative techniques - wikipedia List of narrative techniques Jump to : navigation , search A narrative technique ( also known more narrowly for
literary fictional narratives as a literary technique , literary device , or fictional device ) is any of several specific methods the creator of a narrative
uses to convey what they want -- in other words , a strategy used in the making of a narrative to relay information to the audience and , particularly , to ``
develop '' the narrative , usually in order to make it more complete , complicated , or interesting . Literary techniques are distinguished from literary
elements , which exist inherently in works of writing . Contents ( hide ) 1 Setting 2 Plots 3 Perspective 4 Style 5 Theme 6 Character 7 References Setting (
edit ) Name Definition Example Setting The setting is both the time and geographic location within a narrative or within a work of fiction . A literary element
, the setting initiates the main backdrop and mood of a story , often referred to as the story world . The novel Ulysses by James Joyce is set in Dublin ,
Ireland , the action taking place on a single day , 16 June 1904 .
</item 1>

<item 2>
List of narrative techniques
As a character , she is telling the `` 1,001 stories '' to the King , in order to delay her execution night by night . However , as a framing device her purpose
for existing is to tell the same 1,001 stories to the reader . MacGuffin A plot device coined by Alfred Hitchcock referring to some goal , desired object , or
other motivator that the protagonist pursues , often with little or no narrative explanation as to why it is considered so important . In Hitchcock 's The 39
Steps the MacGuffin is a mysterious set of `` military secrets . '' No one knows what they are , and in the end they mean almost nothing . For all its power ,
mystery , and danger , The One Ring in Lord of the Rings is a MacGuffin that saves the world . The stuff that dreams are made of . The Maltese Falcon is a
powerful MacGuffin in the film of the same name , a supposedly jewel encrusted black bird which creates the greed which propels every character , even the hero
. In medias res Beginning the story in the middle of a sequence of events .
</item 2>

<item 3>
List of narrative techniques
Rape : A Love Story . Stream of consciousness The author uses narrative and stylistic devices to create the sense of an unedited interior monologue ,
characterized by leaps in syntax and punctuation that trace a character 's fragmentary thoughts and sensory feelings . The outcome is a highly lucid perspective
with a plot . Not to be confused with free writing . An example is Ulysses . At one point Leopold Bloom saunters through Dublin musing on `` Pineapple rock ,
lemon platt , butter scotch . A sugar - sticky girl shovelling scoopful of creams for a Christian brother . Some school treat . Bad for their tummies . '' Third
- person narration A text written as if by an impersonal narrator who is not affected by the events in the story . Can be omniscient or limited , the latter
usually being tied to a specific character , a group of characters , or a location . A Song of Ice and Fire is written in multiple limited third - person
narrators that change with each chapter . The Master and Margarita uses an omniscient narrator .
</item 3>

<item 4>
Drawing
The exterior is termed the negative space , and can be as important in the representation as the figure . Objects placed in the background of the figure should
appear properly placed wherever they can be viewed . A study is a draft drawing that is made in preparation for a planned final image . Studies can be used to
determine the appearances of specific parts of the completed image , or for experimenting with the best approach for accomplishing the end goal . However a well
- crafted study can be a piece of art in its own right , and many hours of careful work can go into completing a study . Process ( edit ) A person drawing the
Barberini Faun in Munich Individuals display differences in their ability to produce visually accurate drawings . A visually accurate drawing is described as
being `` recognized as a particular object at a particular time and in a particular space , rendered with little addition of visual detail that can not be seen
in the object represented or with little deletion of visual detail '' . Investigative studies have aimed to explain the reasons why some individuals draw better
than others .
</item 4>

<item 5>
List of narrative techniques
For example , William Shakespeare used a quibble in The Merchant of Venice : Portia saves Antonio in a court of law by pointing out that the agreement called
for a pound of flesh , but no blood , so Shylock can collect only if he sheds no blood . Red herring Diverting attention away from an item of significance . For
example , in mystery fiction , an innocent party may be purposefully cast as highly suspicious through emphasis or descriptive techniques to divert attention
from the true guilty party . Self - fulfilling prophecy Prediction that , by being made , makes itself come true . Early examples include the legend of Oedipus
, and the story of Krishna in the Mahabharata . There is also an example of this in Harry Potter when Lord Voldemort heard a prophecy ( made by Sybill Trelawney
to Dumbledore ) that a boy born at the end of July , whose parents had defied Voldemort thrice and survived , would be made marked as his equal . Because of
this prophecy , Lord Voldemort sought out Harry Potter ( believing him to be the boy spoken of ) and tried to kill him .
</item 5>

<item 6>
List of narrative techniques
29 . ISBN 1 - 134 - 50341 - 5 . Jump up ^ Heath , Peter ( May 1994 ) , `` Reviewed work ( s ) : Story - Telling Techniques in the Arabian Nights by David
Pinault '' , International Journal of Middle East Studies , Cambridge University Press , 26 ( 2 ) : 358 -- 360 , doi : 10.1017 / s0020743800060633 Jump up ^
Heath ( 1994 ) p. 360 Jump up ^ `` Personification - Examples and Definition of Personification '' . 2013 - 06 - 27 . Retrieved 2016 - 08 - 16 . Narrative
Character Antagonist Antihero Archenemy Character arc Characterization Deuteragonist False protagonist Focal character Foil Protagonist Stock character
Supporting character Tritagonist Narrator Tragic hero Plot Action Backstory Cliché Climax Cliffhanger Conflict Deus ex machina Dialogue Dramatic structure
Exposition Eucatastrophe Foreshadowing Flashback Flashforward Frame story In medias res Pace Plot device Plot twist Poetic justice Reveal Self - fulfilling
prophecy Subplot Trope
</item 6>

<item 7>
List of narrative techniques
See also repetitive designation and Chekhov 's gun A narration might begin with a male character who has to break up a schoolyard fight among some boys who are
vying for the attention of a girl , which was introduced to foreshadow the events leading to a dinner time squabble between the character and his twin brother
over a woman , whom both are courting at the same time . Frame story , or a story within a story A main story that hatches a linking series of shorter stories .
Early examples include Panchatantra , Kalila and Dimna , Arabian Nights , and The Decameron . More modern examples are Brian Jacques 's 1999 The Legend of Luke
and Ramsay Wood 's 2011 Kalila and Dimna update , subtitled Fables of Conflict and Intrigue . Framing device A single action , scene , event , setting , or any
element of significance at the beginning and end of a work . The use of framing devices allows frame stories to exist . In Arabian Nights , Scheherazade , the
newly wed wife to the King , is the framing device .
</item 7>

<item 8>
List of narrative techniques
An example of this is in the first chapter of Great Expectations by Charles Dickens : `` A man who had been soaked in water , and smothered in mud , and lamed
by stones , and cut by flints , and stung by nettles , and torn by briars ; who limped , and shivered , and glared and growled ; and whose teeth chattered in
his head as he seized me by the chin '' Satire The use of humor , irony or exaggeration to criticize . An example is Network . One of the earliest examples is
Gullivers Travels , written by Jonathan Swift . The television program South Park is another . Sensory detail sight , sound , taste , touch , smell . The same
as imagery The boot was tough and sinewy between his hard - biting teeth . There was no flavor to speak of except for the blandness of all the dirt that the
boot had soaked up over the years . The only thing the boot reminded him of was the smell of a wet - dog . Understatement A diminishing or softening of a theme
or effect .
</item 8>

<item 9>
List of narrative techniques
This technique frequently occurs within a poetic line grammatically connected to the end of the previous line by enjambment . E.g. , in `` Know then thyself . ‖
Presume not God to scan . '' Distancing effect Deliberately preventing the audience from identifying with characters in order to let them be coolly scrutinized
. Popularized by 20th century playwright Bertolt Brecht . Dramatic visualization Representing an object or character with abundant descriptive detail , or
mimetically rendering gestures and dialogue to make a scene more visual or imaginatively present to an audience . This technique appears at least as far back as
the Arabian Nights . Euphuism An artificial , highly elaborate way of writing or speaking . Named from Euphues ( 1579 ) the prose romance by John Lyly . `` Is
it not far better to abhor sins by the remembrance of others ' faults , than by repentance of thine own follies ? '' ( Euphues , 1 , lecture by the wise
Neapolitan ) Hyperbole Exaggeration used to evoke strong feelings or create an impression which is not meant to be taken literally .
</item 9>

<item 10>
List of narrative techniques
Understatement A diminishing or softening of a theme or effect . The broken ends of the long bone were sticking through the bleeding skin , but it was n't
something that always killed a man . Theme ( edit ) Name Definition Example Irony This discrepancy between expectation and reality occurs in three forms :
situational irony , where a situation features a discrepancy between what is expected and what is actualized ; dramatic irony , where a character is unaware of
pivotal information already revealed to the audience ( the discrepancy here lies in the two levels of awareness between the character and the audience ) ; and
verbal irony , where one states one thing while meaning another . The difference between verbal irony and sarcasm is exquisitely subtle and often contested .
The concept of irony is too often misunderstood in popular usage . Unfortunate circumstances and coincidences do not constitute irony ( nor do they qualify as
being tragic ) . See the Usage controversy section under irony , and the term tragedy . A person hears a prophecy about himself . His endeavor to stop the
prophecy from coming true , makes it come true . Metaphor Evoking imagination by means of using figurative language . Her tears were a river flowing down her
cheeks .
</item 10>

<item 11>
List of narrative techniques
Her tears were a river flowing down her cheeks . Thematic patterning Distributing recurrent thematic concepts and moralistic motifs among various incidents and
frames of a story . In a skillfully crafted tale , thematic patterning may emphasize the unifying argument or salient idea disparate events and disparate frames
have in common . Each of the chapters of Ulysses by James Joyce . Character ( edit ) Name Type Notes Anthropomorphism Form of personification that applies human
- like characteristics to animals and objects The Adventures of Pinocchio by Carlo Collodi or the Cheshire Cat of Alice 's Adventures in Wonderland by Lewis
Carroll Hamartia The character flaw of an initially rich and powerful hero that leads to his tragic downfall . This is also referred to as the tragic flaw .
Oedipus kills his own father because he does n't understand his true parentage . Pathetic fallacy Reflecting a character 's ( usually the protagonist ) mood in
the atmosphere or inanimate objects . Related to anthropomorphism and projection For example , the storm in William Shakespeare 's King Lear , which mirrors
Lear 's mental deterioration .
</item 11>

<item 12>
List of narrative techniques
Author surrogate Characters which are based on authors , usually to support their personal views . Sometimes an intentionally or unintentionally idealized
version of them . A variation is the Mary Sue or Gary Stu , which primarily serves as an idealized self - insertion . Socrates in the writings of Plato . Plato
never speaks in his own voice in his dialogues . In the Second Letter , it says , `` no writing of Plato exists or ever will exist , but those now said to be
his are those of a Socrates become beautiful and new '' . Breaking the fourth wall An author or character addresses the audience directly ( also known as direct
address ) . This may acknowledge to the reader or audience that what is being presented is fiction , or may seek to extend the world of the story to provide the
illusion that they are included in it . The characters in Sesame Street often break the fourth wall when they address their viewers as part of the ongoing
storyline , which is possible because of the high level of suspension of belief afforded by its audience -- children . The American political drama show House
of Cards also uses this technique frequently to let the viewers know what the main character Frank Underwood is thinking and planning .
</item 12>

<item 13>
List of narrative techniques
Sally could no longer hide her secret . Her pregnant belly was bigger than the planet on which she stood . Imagery Forming mental images of a scene using
descriptive words , especially making use of the human senses . The same as sensory detail . When the boots came off his feet with a leathery squeak , a smell
of ferment and fish market immediately filled the small tent . The skin of his toes were red and raw and sensitive . The malodorous air was so toxic he thought
he could almost taste his toes . Leitwortstil Purposefully repeating words that usually express a motif or theme important to the story . This dates back at
least to the Arabian Nights . Metonymy Word or phrase in a figure of speech in which a noun is referenced by something closely associated with it , rather than
explicitly by the noun itself . This is not to be confused with synecdoche , in which a part of the whole stands for the thing itself . Metonomy : The boxer
threw in the towel . Synecdoche : She gave her hand in marriage .
</item 13>

<item 14>
List of narrative techniques
Personification Using comparative metaphors and similes to give living characteristics to abstract concepts and non-human entities Taken from Act I , Scene II
of Romeo and Juliet : `` When well - appareled April on the heel / Of limping winter treads . '' References ( edit ) Jump up ^ Orehovec , Barbara ( 2003 ) .
Revisiting the Reading Workshop : A Complete Guide to Organizing and Managing an Effective Reading Workshop That Builds Independent , Strategic Readers (
illustrated ed . ) . Scholastic Inc. p. 89 . ISBN 0439444047 . Jump up ^ Demchick , Harrison ( 2013 - 09 - 26 ) . `` Techniques and Tension in Breaking Bad '' .
Huffington Post . Retrieved 2017 - 11 - 14 . Jump up ^ `` Literature Glossary - Defamiliarization '' . www.shmoop.com . Retrieved 2017 - 11 - 14 . Jump up ^ ``
Allegory Examples '' . YourDictionary . Retrieved 2017 - 11 - 14 .
</item 14>

<item 15>
Atticus Finch
This kind of character development , where motivations and ideals between characters , for reasons of plot , are changed is not unusual in the process of
creative writing . Apart from the more progressive depiction of Atticus , the depiction of the town itself , especially the African - American characters , is
also dramatically altered between the two drafts. Real - life comparisons with Lee 's father , Amasa Coleman Lee , have also been made in the two differing
versions of Atticus in that originally Amasa Lee was in favor of segregation but became more liberal later in life , later changing his views to those of
Integration . Tay Hohoff , Lee 's editor , has also been argued to have played a major part in the character development of the novel and particularly Atticus '
liberal transformation . Jonathan Mahler of The New York Times notes in his article The Invisible Hand Behind Harper Lee 's ' To Kill a Mockingbird ' that Ms.
Hohoff , at the same time as she was guiding Ms. Lee through the Mockingbird re-write , was working on her own biography of the early - 20th - century New York
activist and humanist John Lovejoy Elliot .
</item 15>

<item 16>
List of narrative techniques
res Pace Plot device Plot twist Poetic justice Reveal Self - fulfilling prophecy Subplot Trope Kishōtenketsu Setting Backstory Utopia Dystopia Alternate history
Fictional location city country universe Theme Leitmotif Metaphor Moral Motif Irony Style Allegory Bathos Diction Figure of speech Imagery Narrative techniques
Narration Stylistic device Suspension of disbelief Symbolism Tone Mode Mood Structure Linear narrative Nonlinear narrative films television series Types of
fiction with multiple endings Form Comics Epic Fable Fabliau Fairy tale Folktale Flash fiction Legend Novella Novel Parable Play Poem Screenplay Short story
Genre Action fiction Adventure Comic Crime Docufiction Epistolary Erotic Fiction Fantasy Gothic Historical Horror Magic realism Mystery Nautical Paranoid
Philosophical Picaresque Political Psychological Romance Saga Satire Science Speculative Superhero Thriller Urban Western List of writing genres Narration First
- person Multiple narrators Stream of consciousness Stream of unconsciousness Unreliable Tense Past Present Future Related Audience Author Creative nonfiction
Fiction writing Literary theory Literary science Narratology Monomyth Rhetoric Screenwriting Storytelling Tellability Literature portal Literary composition
General topics Literature Fiction writing Writer Characterization Exposition Description Writer 's block Techniques / devices
</item 16>

<item 17>
List of narrative techniques
If it 's not going to be fired , it should n't be hanging there . '' -- Anton Chekhov Unreliable narrator The narrator of the story is not sincere , or
introduces a bias in their narration and possibly misleads the reader , hiding or minimizing events , characters , or motivations . An example is The Murder of
Roger Ackroyd . The novel includes an unexpected plot twist at the end of the novel . In the last chapter , Sheppard describes how he was an unreliable narrator
. Perspective ( edit ) Name Definition Example Audience surrogate A character who expresses the questions and confusion of the audience , with whom the audience
can identify . Frequently used in detective fiction and science fiction , where the character asks a central character how he or she accomplished certain deeds
, for the purpose of inciting that character to explain ( for the curious audience ) his or her methods , or a character asking a relatively educated person to
explain what amounts to the backstory . Dr Watson in the Sherlock Holmes stories . Scott Evil , played by Seth Green , son of Dr. Evil on the Austin Powers
movies . Author surrogate Characters which are based on authors , usually to support their personal views .
</item 17>

<item 18>
List of narrative techniques
The Master and Margarita uses an omniscient narrator . Style ( edit ) See also : Figure of speech Name Definition Example Allegory A symbolic fiction story .
C.S. Lewis 's The Lion , the Witch , and the Wardrobe is a religious allegory with Aslan as Christ and Edmund as Judas . Alliteration Repeating the same letter
or consonant sound at the beginning of adjacent or closely connected words . In the film V for Vendetta the main character performs a couple of soliloquies with
a heavy use of alliteration , e.g. , `` Voilà ! In view , a humble vaudevillian veteran , cast vicariously as both victim and villain by the vicissitudes of
Fate . This visage , no mere veneer of vanity , is a vestige of the vox populi , now vacant , vanished , as the once vital voice of the verisimilitude now
venerates what they once vilified .
</item 18>

<item 19>
List of narrative techniques
His parents died protecting him , and when Voldemort tried to cast a killing curse on Harry , it rebounded and took away most of his strength , and gave Harry
Potter a unique ability and connection with the Dark Lord thus marking him as his equal . Story within a story ( Hypodiegesis ) A story told within another
story . See also frame story . In Stephen King 's The Wind Through the Keyhole , of the Dark Tower series , the protagonist tells a story from his past to his
companions , and in this story he tells another relatively unrelated story . Ticking clock scenario Threat of impending disaster -- often used in thrillers
where salvation and escape are essential elements In the TV show `` 24 '' , the main character , Jack Bauer often finds himself interrogating a terrorist who is
caught in order to disarm a bomb . Chekhov 's gun A dramatic principle that requires every element in a narrative to be irreplaceable , with anything else
removed . `` Remove everything that has no relevance to the story . If you say in the first chapter that there is a rifle hanging on the wall , in the second or
third chapter it absolutely must go off .
</item 19>

<item 20>
List of narrative techniques
Defamiliarization Taking an everyday object and presenting it in a way that is weirdly unfamiliar so that we see the object in a new way . Coined by the early
20th - century Russian literary critic Viktor Shklovsky in `` Art as Technique . '' In , Swift 's Gulliver 's Travels when Gulliver visits the land of the
giants and sees a giant woman 's skin he sees it is anything but smooth and beautiful when viewed up close . First - person narration A text presented from the
point of view of a character , especially the protagonist , as if the character is telling the story themselves . ( Breaking the fourth wall is an option , but
not a necessity , of this format . ) Mark Twain 's Adventures of Huckleberry Finn uses the title character as the narrator , while Sherlock Holmes is primarily
told from Watson 's perspective . Magical realism Describing events in a real - world setting but with magical trappings , often incorporating local customs and
invented beliefs . Different from urban fantasy in that the magic itself is not the focus of the story . Particularly popular with Latin American authors like
Gabriel García Márquez and Jorge Luis Borges .
</item 20>
=== END ITEM id=2a7b8fc935b432b8 ===

=== ITEM id=a5f8f3ed05c9a1d4 ===
Gold sentences and facts:
Sentence 0: Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A ' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B ' and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark .
  Fact 0.0: All subjects are taken on the same level, and there is no higher or standard grade as in the past.
  Fact 0.1: There are three pass levels, each with different pass requirements.
  Fact 0.2: The first pass level is a pass with Higher certificate.
  Fact 0.3: To pass with Higher certificate, a learner must obtain 40% in home language, 40% in two other subjects, and 30% in three other subjects.
  Fact 0.4: A learner who passed matric with Higher certificate level cannot enroll for a University Degree.
  Fact 0.5: A learner who passed matric with Higher certificate level cannot enroll for a Diploma at an institute of higher learning.
  Fact 0.6: The mean mark in any subject is usually about 55.
  Fact 0.7: Only a small proportion of candidates score an 'A' in any subject, from as little as 2% to a maximum of about 10% in subjects taken by highly select groups.
  Fact 0.8: A further 8 to 15% of candidates are likely to gain a 'B' in a subject.
  Fact 0.9: About 20 to 25% of candidates achieve a 'C' grade.
  Fact 0.10: The National Senior Certificate is a group certificate.
  Fact 0.11: The National Senior Certificate records an aggregate mark.

Retrieved items:
<item 1>
National Senior Certificate
The IEB operates on a national level catering primarily for independent schools . Contents ( hide ) 1 Subject requirements 1.1 Group A : Fundamentals (
Compulsory ) 1.2 Group B : Electives 2 Life Orientation 3 Assessment 4 Level system ( 1 to 7 ) 5 The 5 % language compensation 6 University entrance 7 See also
8 References 9 External links Subject requirements. ( edit ) Learners study at least 7 subjects - 4 compulsory and at least 3 electives . All subjects are
written on one grade only and are no longer written on Higher or Standard Grade . Not all schools offer the full range of Elective subjects listed here . Each
school may offer subjects specific to its academic orientation . For example , Agriculture Schools offer the agriculture - orientated subjects whereas technical
Schools offer the practical and mechanical - orientated subjects.
</item 1>

<item 2>
National Senior Certificate
V Group a : fundamentals ( compulsory ) ( edit ) Learners must study 4 compulsory subjects , Two official languages of South Africa must be studied : Afrikaans
English Ndebele Northern Sotho Sesotho Siswati Tsonga Tswana Venda Xhosa Zulu Mathematics or Mathematical Literacy Life Orientation Group B : electives ( edit )
At least 3 subjects from the following : Accounting Agricultural Management Practices Agricultural Sciences Agricultural Technology Business Studies Civil
Technology Computer Applications Technology ( previously Computer Studies Standard Grade - Literacy ) Consumer Studies Dance Studies Design Dramatic Arts
Economics Electrical Technology Engineering Graphics & Design Geography History Hospitality Studies ( previously Home Economics ) Information Technology (
previously Computer Studies Higher Grade - Programming ) Life Sciences ( previously Biology ) Mechanical Technology Music Physical Science Religion Studies
Second Additional Language Third Additional Language Tourism Visual Arts Life Orientation ( edit ) Life Orientation ( colloquially abbreviated as `` LO '' ) has
been introduced into the senior high school phase as an examination subject . Life Orientation is a broad - learning subject that covers non-academic skills
needed in everyday life .
</item 2>

<item 3>
National Senior Certificate
Life Orientation is a broad - learning subject that covers non-academic skills needed in everyday life . Life Orientation is examined , marked and moderated
internally and comprises the following sections : World of Work , helping learners find guidance in their choice of career and prepare them for the working
world Health Education , this sections includes sex education , HIV / Aids talks , pregnancy , etc . Physical Education , involves physical exercise and
training , it is done on a separate basis but eventually forms part of the Life Orientation mark Religious Education , each South African school decides which
religion to adhere to ( as according to the South African schools act ) , learners may be exempted from these classes . In practice this means that learners may
be exempted from , example , the Bible Studies class , but are compelled to attend the Religious Studies class ( which deals with all religions as a study ) .
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens .
</item 3>

<item 4>
National Senior Certificate
To study for a bachelor 's degree at a South African university requires that the applicant has at least an NSC endorsed by Umalusi , with a pass of 30 % in the
chosen university 's language of learning and teaching , as well as a level 4 or higher in the following list of designated , 19 - credit subjects : Accounting
Agricultural Sciences Business Studies Dramatic Arts Economics Engineering Graphics and Design Geography History Consumer Studies Information Technology
Languages ( one language of learning and teaching at a higher education institution and two other recognised language subjects ) Life Sciences Mathematics
Mathematical Literacy Music Physical Sciences Religion Studies Visual Arts See also ( edit ) High school # South Africa Matriculation in South Africa
Independent Examinations Board References ( edit ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : QUESTION 757 , DATE OF PUBLICATION OF INTERNAL QUESTION PAPER :
11 / 03 / 2011 ( INTERNAL QUESTION PAPER : 06 / 2011 ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : WRITTEN REPLY TO QUESTION 469 , DATE OF PUBLICATION IN
INTERNAL QUESTION PAPER : 26 - 03 - 2007 ( INTERNAL QUESTION PAPER NO.
</item 4>

<item 5>
National Senior Certificate
Matric results are usually out of 400 marks . Level system ( 1 to 7 ) ( edit ) Level 7 : 80 - 100 % ( Outstanding achievement ) Level 6 : 70 - 79 % (
Meritorious achievement ) Level 5 : 60 - 69 % ( Substantial achievement ) Level 4 : 50 - 59 % ( Moderate achievement ) Level 3 : 40 - 49 % ( Adequate
achievement ) Level 2 : 30 - 39 % ( Elementary achievement ) Level 1 : 0 - 29 % ( Not achieved - Fail ) The 5 % language compensation ( edit ) Language
compensation is described by several sources : `` To the final mark is added the language compensation , which is 5 % of the mark attained by the candidate for
all non-language subjects , for candidates whose mother tongue is not English or Afrikaans . The 5 % compensates learners for the disadvantage suffered by these
candidates being instructed in a language that is not their mother tongue . ''
</item 5>

<item 6>
National Senior Certificate
There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in
two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University
Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A
' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B '
and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark . The Department of Basic
Education has responsibility for general educational policy to be implemented by nine provincial education departments and private providers such as the
Independent Examinations Board ( IEB ) . There are nine provincial examination boards and three independent boards , of which the IEB is the biggest . The IEB
operates on a national level catering primarily for independent schools .
</item 6>

<item 7>
National Senior Certificate
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens . Assessment ( edit ) There are three types of
subjects : General Subjects An end - of - year examination : 75 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical
Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical component : 25 % of the
total mark Language Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Oral
Examination : 25 % of the total mark Continuous Assessment ( CASS ) includes all the tests , examinations , tasks , activities , orals and projects done
throughout the year . Matric results are usually out of 400 marks .
</item 7>

<item 8>
National Senior Certificate
For example a learner who obtains a mark of zero ( 0 ) out of 300 will obtain 5 % of zero ( which is zero ) for language compensation ; a learner who obtains 10
out of 300 will receive 5 % of 10 , which is 0 , 5 marks , for language compensation ; a learner who obtains 100 out of 300 marks will obtain an additional 5
marks for language compensation . '' This kind of compensation has some impact on pass rates , but does provide significant impact at the upper end of the scale
, affecting those applying for admission to university . For example , a qualifying learner obtaining 95 % would receive 95 x 1.05 = 99.75 % ( which rounds to
100 % ) . A learner obtaining 40 % would receive 40 x 1.05 = 42.0 % . University entrance ( edit ) In addition to minimum grades required in each subject ,
universities either set their own entrance tests and / or use the National Benchmark Tests ( NBT ) .
</item 8>

<item 9>
National Senior Certificate
: 10 - 2007 ) Jump up ^ Politicsweb , 3 January 2011 , `` Umalusi explains matric mark adjustments '' , Dr Sizwe Mabizela , 03 January 2011 Jump up ^
http://nbt.ac.za/ About NBT Retrieved 21 March 2011 Jump up ^ http://wced.pgwc.gov.za/circulars/circulars08/e33_08.html External links ( edit ) Department of
Education official site IEB official site Retrieved from `` https://en.wikipedia.org/w/index.php?title=National_Senior_Certificate&oldid=837110357 '' Categories
: Education in South Africa Secondary school qualifications Hidden categories : Articles needing additional references from April 2010 All articles needing
additional references Talk Contents About Wikipedia Add links This page was last edited on 18 April 2018 , at 19 : 39 . About Wikipedia
</item 9>

<item 10>
National Senior Certificate
National Senior certificate - wikipedia National Senior certificate Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( April 2010 ) ( Learn how and
when to remove this template message ) The National Senior Certificate or NSC is a high school diploma and is the main school - leaving certificate in South
Africa . This certificate is commonly known as the matriculation ( matric ) certificate , as grade 12 is the matriculation grade . The NSC , previously known as
the Further Education and Training Certificate or FETC , replaced the Senior Certificate with effect from 2008 and was phased in starting with grade 10 in 2006
. Pupils study at least seven subjects , including two compulsory official South African languages , either Mathematics or Mathematical Literacy , Life
Orientation and three elective subjects . Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass
levels , each with different pass requirements.
</item 10>
=== END ITEM id=a5f8f3ed05c9a1d4 ===
