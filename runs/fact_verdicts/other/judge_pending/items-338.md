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

This file has 5 items.

=== ITEM id=2507ee977bc05f56 ===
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
The text combines citations on narrative techniques and literary terminology with a broad taxonomy of storytelling. It lists character roles, plot elements,
setting, theme, style, mood, structure, forms, genres, and narration methods, alongside related topics such as narratology, rhetoric, screenwriting, and
storytelling. References include works by Fiske, Abrams and Harpham, Graham Allen, and Peter Heath, plus online entries on personification and narrative
techniques.
</item 1>

<item 2>
Narrative techniques are methods creators use to convey information and develop a story, making it more complete, complex, or engaging. They differ from
literary elements, which are inherent features of a work. Setting—time and place—establishes a story’s backdrop and mood. In *Ulysses*, James Joyce uses
detailed, realistic Dublin locations over one day, while also linking them to places and episodes in Homer’s *Odyssey*.
</item 2>

<item 3>
List of narrative techniques
Defamiliarization Taking an everyday object and presenting it in a way that is weirdly unfamiliar so that we see the object in a new way . Coined by the early
20th - century Russian literary critic Viktor Shklovsky in `` Art as Technique . '' In , Swift 's Gulliver 's Travels when Gulliver visits the land of the
giants and sees a giant woman 's skin he sees it is anything but smooth and beautiful when viewed up close . First - person narration A text presented from the
point of view of a character , especially the protagonist , as if the character is telling the story themselves . ( Breaking the fourth wall is an option , but
not a necessity , of this format . ) Mark Twain 's Adventures of Huckleberry Finn uses the title character as the narrator , while Sherlock Holmes is primarily
told from Watson 's perspective . Magical realism Describing events in a real - world setting but with magical trappings , often incorporating local customs and
invented beliefs . Different from urban fantasy in that the magic itself is not the focus of the story . Particularly popular with Latin American authors like
Gabriel García Márquez and Jorge Luis Borges .
</item 3>

<item 4>
List of narrative techniques
See also repetitive designation and Chekhov 's gun A narration might begin with a male character who has to break up a schoolyard fight among some boys who are
vying for the attention of a girl , which was introduced to foreshadow the events leading to a dinner time squabble between the character and his twin brother
over a woman , whom both are courting at the same time . Frame story , or a story within a story A main story that hatches a linking series of shorter stories .
Early examples include Panchatantra , Kalila and Dimna , Arabian Nights , and The Decameron . More modern examples are Brian Jacques 's 1999 The Legend of Luke
and Ramsay Wood 's 2011 Kalila and Dimna update , subtitled Fables of Conflict and Intrigue . Framing device A single action , scene , event , setting , or any
element of significance at the beginning and end of a work . The use of framing devices allows frame stories to exist . In Arabian Nights , Scheherazade , the
newly wed wife to the King , is the framing device .
</item 4>

<item 5>
The passage outlines narrative techniques: an unreliable narrator misleads or withholds information (Dr. Sheppard in *The Murder of Roger Ackroyd*); an audience
surrogate voices viewers’ questions (Dr. Watson in Sherlock Holmes); an author surrogate reflects or idealizes the author (Socrates in Plato’s dialogues); and
breaking the fourth wall directly addresses the audience (as in *Sesame Street* and *House of Cards*).
</item 5>

<item 6>
The passage defines several narrative techniques and stylistic devices. **Defamiliarization**, coined by Viktor Shklovsky, presents familiar things as strange
to reveal them anew; in *Gulliver’s Travels*, Gulliver sees a giant woman’s skin differently up close. **First-person narration** tells a story through a
character’s perspective, as in *Huckleberry Finn* and Watson’s Sherlock Holmes accounts. **Magical realism** blends magic with realistic settings without making
magic the central
</item 6>

<item 7>
List of narrative techniques
The Master and Margarita uses an omniscient narrator . Style ( edit ) See also : Figure of speech Name Definition Example Allegory A symbolic fiction story .
C.S. Lewis 's The Lion , the Witch , and the Wardrobe is a religious allegory with Aslan as Christ and Edmund as Judas . Alliteration Repeating the same letter
or consonant sound at the beginning of adjacent or closely connected words . In the film V for Vendetta the main character performs a couple of soliloquies with
a heavy use of alliteration , e.g. , `` Voilà ! In view , a humble vaudevillian veteran , cast vicariously as both victim and villain by the vicissitudes of
Fate . This visage , no mere veneer of vanity , is a vestige of the vox populi , now vacant , vanished , as the once vital voice of the verisimilitude now
venerates what they once vilified .
</item 7>

<item 8>
List of narrative techniques
This technique frequently occurs within a poetic line grammatically connected to the end of the previous line by enjambment . E.g. , in `` Know then thyself . ‖
Presume not God to scan . '' Distancing effect Deliberately preventing the audience from identifying with characters in order to let them be coolly scrutinized
. Popularized by 20th century playwright Bertolt Brecht . Dramatic visualization Representing an object or character with abundant descriptive detail , or
mimetically rendering gestures and dialogue to make a scene more visual or imaginatively present to an audience . This technique appears at least as far back as
the Arabian Nights . Euphuism An artificial , highly elaborate way of writing or speaking . Named from Euphues ( 1579 ) the prose romance by John Lyly . `` Is
it not far better to abhor sins by the remembrance of others ' faults , than by repentance of thine own follies ? '' ( Euphues , 1 , lecture by the wise
Neapolitan ) Hyperbole Exaggeration used to evoke strong feelings or create an impression which is not meant to be taken literally .
</item 8>

<item 9>
The passage outlines narrative techniques: foreshadowing plants clues to later events; frame stories and framing devices connect embedded tales (as Scheherazade
does in *Arabian Nights*); a MacGuffin motivates characters despite limited intrinsic importance; in medias res starts mid-action, while a narrative hook grabs
attention. Ochi ends rakugo with a punchline; plot twists overturn expectations; stories within stories embed narratives; ticking-clock scenarios create
urgency; and Chekhov’s gun
</item 9>

<item 10>
List of narrative techniques
Personification Using comparative metaphors and similes to give living characteristics to abstract concepts and non-human entities Taken from Act I , Scene II
of Romeo and Juliet : `` When well - appareled April on the heel / Of limping winter treads . '' References ( edit ) Jump up ^ Orehovec , Barbara ( 2003 ) .
Revisiting the Reading Workshop : A Complete Guide to Organizing and Managing an Effective Reading Workshop That Builds Independent , Strategic Readers (
illustrated ed . ) . Scholastic Inc. p. 89 . ISBN 0439444047 . Jump up ^ Demchick , Harrison ( 2013 - 09 - 26 ) . `` Techniques and Tension in Breaking Bad '' .
Huffington Post . Retrieved 2017 - 11 - 14 . Jump up ^ `` Literature Glossary - Defamiliarization '' . www.shmoop.com . Retrieved 2017 - 11 - 14 . Jump up ^ ``
Allegory Examples '' . YourDictionary . Retrieved 2017 - 11 - 14 .
</item 10>

<item 11>
List of narrative techniques
If it 's not going to be fired , it should n't be hanging there . '' -- Anton Chekhov Unreliable narrator The narrator of the story is not sincere , or
introduces a bias in their narration and possibly misleads the reader , hiding or minimizing events , characters , or motivations . An example is The Murder of
Roger Ackroyd . The novel includes an unexpected plot twist at the end of the novel . In the last chapter , Sheppard describes how he was an unreliable narrator
. Perspective ( edit ) Name Definition Example Audience surrogate A character who expresses the questions and confusion of the audience , with whom the audience
can identify . Frequently used in detective fiction and science fiction , where the character asks a central character how he or she accomplished certain deeds
, for the purpose of inciting that character to explain ( for the curious audience ) his or her methods , or a character asking a relatively educated person to
explain what amounts to the backstory . Dr Watson in the Sherlock Holmes stories . Scott Evil , played by Seth Green , son of Dr. Evil on the Austin Powers
movies . Author surrogate Characters which are based on authors , usually to support their personal views .
</item 11>

<item 12>
List of narrative techniques
Her tears were a river flowing down her cheeks . Thematic patterning Distributing recurrent thematic concepts and moralistic motifs among various incidents and
frames of a story . In a skillfully crafted tale , thematic patterning may emphasize the unifying argument or salient idea disparate events and disparate frames
have in common . Each of the chapters of Ulysses by James Joyce . Character ( edit ) Name Type Notes Anthropomorphism Form of personification that applies human
- like characteristics to animals and objects The Adventures of Pinocchio by Carlo Collodi or the Cheshire Cat of Alice 's Adventures in Wonderland by Lewis
Carroll Hamartia The character flaw of an initially rich and powerful hero that leads to his tragic downfall . This is also referred to as the tragic flaw .
Oedipus kills his own father because he does n't understand his true parentage . Pathetic fallacy Reflecting a character 's ( usually the protagonist ) mood in
the atmosphere or inanimate objects . Related to anthropomorphism and projection For example , the storm in William Shakespeare 's King Lear , which mirrors
Lear 's mental deterioration .
</item 12>

<item 13>
List of narrative techniques
Rape : A Love Story . Stream of consciousness The author uses narrative and stylistic devices to create the sense of an unedited interior monologue ,
characterized by leaps in syntax and punctuation that trace a character 's fragmentary thoughts and sensory feelings . The outcome is a highly lucid perspective
with a plot . Not to be confused with free writing . An example is Ulysses . At one point Leopold Bloom saunters through Dublin musing on `` Pineapple rock ,
lemon platt , butter scotch . A sugar - sticky girl shovelling scoopful of creams for a Christian brother . Some school treat . Bad for their tummies . '' Third
- person narration A text written as if by an impersonal narrator who is not affected by the events in the story . Can be omniscient or limited , the latter
usually being tied to a specific character , a group of characters , or a location . A Song of Ice and Fire is written in multiple limited third - person
narrators that change with each chapter . The Master and Margarita uses an omniscient narrator .
</item 13>

<item 14>
List of narrative techniques
His parents died protecting him , and when Voldemort tried to cast a killing curse on Harry , it rebounded and took away most of his strength , and gave Harry
Potter a unique ability and connection with the Dark Lord thus marking him as his equal . Story within a story ( Hypodiegesis ) A story told within another
story . See also frame story . In Stephen King 's The Wind Through the Keyhole , of the Dark Tower series , the protagonist tells a story from his past to his
companions , and in this story he tells another relatively unrelated story . Ticking clock scenario Threat of impending disaster -- often used in thrillers
where salvation and escape are essential elements In the TV show `` 24 '' , the main character , Jack Bauer often finds himself interrogating a terrorist who is
caught in order to disarm a bomb . Chekhov 's gun A dramatic principle that requires every element in a narrative to be irreplaceable , with anything else
removed . `` Remove everything that has no relevance to the story . If you say in the first chapter that there is a rifle hanging on the wall , in the second or
third chapter it absolutely must go off .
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
Author surrogate Characters which are based on authors , usually to support their personal views . Sometimes an intentionally or unintentionally idealized
version of them . A variation is the Mary Sue or Gary Stu , which primarily serves as an idealized self - insertion . Socrates in the writings of Plato . Plato
never speaks in his own voice in his dialogues . In the Second Letter , it says , `` no writing of Plato exists or ever will exist , but those now said to be
his are those of a Socrates become beautiful and new '' . Breaking the fourth wall An author or character addresses the audience directly ( also known as direct
address ) . This may acknowledge to the reader or audience that what is being presented is fiction , or may seek to extend the world of the story to provide the
illusion that they are included in it . The characters in Sesame Street often break the fourth wall when they address their viewers as part of the ongoing
storyline , which is possible because of the high level of suspension of belief afforded by its audience -- children . The American political drama show House
of Cards also uses this technique frequently to let the viewers know what the main character Frank Underwood is thinking and planning .
</item 16>

<item 17>
List of narrative techniques
29 . ISBN 1 - 134 - 50341 - 5 . Jump up ^ Heath , Peter ( May 1994 ) , `` Reviewed work ( s ) : Story - Telling Techniques in the Arabian Nights by David
Pinault '' , International Journal of Middle East Studies , Cambridge University Press , 26 ( 2 ) : 358 -- 360 , doi : 10.1017 / s0020743800060633 Jump up ^
Heath ( 1994 ) p. 360 Jump up ^ `` Personification - Examples and Definition of Personification '' . 2013 - 06 - 27 . Retrieved 2016 - 08 - 16 . Narrative
Character Antagonist Antihero Archenemy Character arc Characterization Deuteragonist False protagonist Focal character Foil Protagonist Stock character
Supporting character Tritagonist Narrator Tragic hero Plot Action Backstory Cliché Climax Cliffhanger Conflict Deus ex machina Dialogue Dramatic structure
Exposition Eucatastrophe Foreshadowing Flashback Flashforward Frame story In medias res Pace Plot device Plot twist Poetic justice Reveal Self - fulfilling
prophecy Subplot Trope
</item 17>

<item 18>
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
</item 18>

<item 19>
List of narrative techniques
As a character , she is telling the `` 1,001 stories '' to the King , in order to delay her execution night by night . However , as a framing device her purpose
for existing is to tell the same 1,001 stories to the reader . MacGuffin A plot device coined by Alfred Hitchcock referring to some goal , desired object , or
other motivator that the protagonist pursues , often with little or no narrative explanation as to why it is considered so important . In Hitchcock 's The 39
Steps the MacGuffin is a mysterious set of `` military secrets . '' No one knows what they are , and in the end they mean almost nothing . For all its power ,
mystery , and danger , The One Ring in Lord of the Rings is a MacGuffin that saves the world . The stuff that dreams are made of . The Maltese Falcon is a
powerful MacGuffin in the film of the same name , a supposedly jewel encrusted black bird which creates the greed which propels every character , even the hero
. In medias res Beginning the story in the middle of a sequence of events .
</item 19>

<item 20>
Narrative techniques shape how stories convey information, develop themes, and engage audiences, unlike inherent elements such as setting. The text surveys
rhetorical devices (pathos, irony, metaphor, repetition, imagery, satire), plot devices (foreshadowing, twists, cliffhangers, flashbacks, red herrings,
Chekhov’s gun), narrative structures and perspectives (frames, stories within stories, multiple viewpoints, first-/second-/third-person narration, stream of
consciousness), and devices such as unreliable
</item 20>
=== END ITEM id=2507ee977bc05f56 ===

=== ITEM id=db44b67b2ec9830e ===
Gold sentences and facts:
Sentence 0: In September, The Fader published an interview with CupcakKe, which she discussed her new album that would address "rape, and everything else".
  Fact 0.0: The Fader published an interview with CupcakKe in September.
  Fact 0.1: In the interview, CupcakKe discussed her new album.
  Fact 0.2: CupcakKe's new album would address "rape, and everything else".
Sentence 1: The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.
  Fact 1.0: The Fader, stylized as The FADER, is a New York City-based music magazine.
  Fact 1.1: The Fader was launched in 1999.
  Fact 1.2: The Fader was launched by Rob Stone and Jon Cohen.
  Fact 1.3: The Fader covers music, style and culture.
Sentence 2:  It was the first print publication to be released on iTunes.
  Fact 2.0: The Fader was the first print publication to be released on iTunes.

Retrieved items:
<item 1>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 1>

<item 2>
Paper (magazine)
Paper, stylized as PAPER, is a New York City-based independent magazine focusing on fashion, popular culture, nightlife, music, art and film.

 Past cover models include Kim Kardashian, Demi Lovato, Katy Perry, Miley Cyrus, Prince, CL, and Jennifer Lopez.
</item 2>

<item 3>
State (magazine)
State.ie (formerly State Magazine) is an Irish website and formerly a monthly music magazine, which launched in April 2008 and ceased to print in January 2009
having published a total of ten issues.

 The magazine continues online and was voted Best Music Site in 2008 and Best Web Publication in 2010 in the Irish Web Awards.

 Originally the concept of the magazine involved a hard copy of which there was a charge to purchase, however after six issues it was decided to make the
magazine's content free both online and in print.

 The first issue, April 2008, appeared on Irish shelves on 6 March 2008 and featured Michael Stipe of R.E.M. on the cover.

 This immediately garnered comparisons between the new magazine's similarities with "Hot Press" who featured Stipe on their cover at the same time, a move
widely thought to be an attempt by Hot Press to stifle State's status as a serious 'alternative' to the more established local magazine.

 At a price of €5.50, "State" charged €2 more than "Hot Press".
</item 3>

<item 4>
The entries profile publishers, periodicals, and literary figures: Random House imprints Villard and Simon & Schuster; Macedonian weekly *Makedonsko Sonce*;
Nepalese regent and pioneering author Queen Tripurasundari; print-on-demand firm Mimeo; stamp reference Minkus; radical Black British publisher
Bogle-L’Ouverture; spiritual media company Sounds True; historical reprint specialist Applewood; podsafe music network PMN; speculative-fiction zine *LC
</item 4>

<item 5>
Audacious (CupcakKe album)
In September, The Fader published an interview with CupcakKe, which she discussed her new album that would address "rape, and everything else".
</item 5>

<item 6>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 6>

<item 7>
Scott Poulson-Bryant
Scott Poulson-Bryant is an award-winning American journalist and author.

 One of the co-founding editors of Vibe magazine in 1992 (and the editor who gave the magazine its name), Poulson-Bryant's journalism, profiles, reviews, and
essays have appeared in such publications as the "New York Times", "the Village Voice", "Rolling Stone", "Spin", "Essence", "Ebony", and "The Source".

 He is the author of "HUNG: A Meditation on the Measure of Black Men in America" (published by Doubleday Books in 2006) and a novel called "The VIPs".
</item 7>

<item 8>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 8>

<item 9>
Hänt Bild (Swedish weekly, 2003–, Aller); Hänt Extra (Swedish celebrity/youth weekly); Girlfriends (lesbian culture, 1993–2006); Rap-Up (hip-hop/R&B quarterly,
2001–); Sculptural Pursuit (quarterly art); DIVA (UK lesbian monthly, 1994–); Elle (global fashion/lifestyle, founded 1945); Girls’ Life (US teen, 1994–
</item 9>

<item 10>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 10>

<item 11>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 11>

<item 12>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 12>

<item 13>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 13>

<item 14>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 14>

<item 15>
Lady Churchill's Rosebud Wristlet
Lady Churchill's Rosebud Wristlet (LCRW) is a twice-yearly small press zine published by Small Beer Press, edited by Gavin Grant and Kelly Link.

 It contains an eclectic mix of fiction, poetry, and nonfiction, with an emphasis on speculative fiction, fantasy or slipstream.

 Link, Karen Joy Fowler, and Ursula K. Le Guin are among the most prominent of writers who have published in "LCRW".
</item 15>

<item 16>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 16>

<item 17>
The Fader
The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.

 It was the first print publication to be released on iTunes.
</item 17>

<item 18>
Insurgent49
Insurgent49 was an alternative monthly newspaper based in Anchorage, Alaska.

 It was initially established as a website, which was updated weekly.

 The first online edition was published April 1, 2005; the first print edition was published October 2005.

 The paper continued print publication through the March issue, but reverted to online publication only as of the April 2006 edition.

 At the 2006 Alaska Press Club Conference, the paper received several awards.
</item 18>

<item 19>
Sculptural Pursuit
Sculptural Pursuit was a quarterly art/literary magazine published by Hammer & Pen Productions, a Denver, Colorado publishing company.

 The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
</item 19>

<item 20>
Rap-Up
Rap-Up is a magazine launched in 2001 by founder Devin Lazerine.

 The publication was originally a website devoted to hip hop, until Lazerine decided to pitch the possibility of a magazine to several publishers.

 The magazine is focused on the hip hop and R&B aspect of the music industry, and predominantly features interviews with artists, actors and other entertainers.

 Issued quarterly, the magazine's target audience was the 14 to 28 demographic, although the demographic has become older over time.
</item 20>
=== END ITEM id=db44b67b2ec9830e ===

=== ITEM id=1da7e19a8a15c641 ===
Gold sentences and facts:
Sentence 0:  Her personal best throw is 58.87 metres, achieved at the 2002 Asian Games in Busan.
  Fact 0.0: Her personal best throw is 58.87 metres.
  Fact 0.1: She achieved her personal best throw at the 2002 Asian Games.
  Fact 0.2: The 2002 Asian Games were held in Busan.
Sentence 1:  A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.
  Fact 1.0: A total of 460 athletes took part in the competition.
  Fact 1.1: The athletes comprised 281 men and 179 women.
  Fact 1.2: The athletes came from 39 nations.

Retrieved items:
<item 1>
Lee Young-sun
Lee Young-Sun (born 21 February 1974) is a retired female javelin thrower from South Korea.

 Her personal best throw is 58.87 metres, achieved at the 2002 Asian Games in Busan.
</item 1>

<item 2>
Cleopatra Borel
Cleopatra Borel (from 2005 until 2010 Borel-Brown; born 10 March 1979) is a female shot putter from Plaisance, Mayaro, Trinidad and Tobago.

 Her personal best throw is 19.42 metres, achieved in July 2011 at the Paris Diamond League Meeting.

 She has a personal best of 19.48 metres on the indoor track, achieved in February 2004 in Blacksburg.
</item 2>

<item 3>
Zhao Qinggang
Zhao Qinggang (; born 24 July 1985) is a Chinese track and field athlete who competes in the javelin throw.

 His 89.15 m personal best throw, set in 2014, is the Chinese record.

 It was also the Asian record until surpassed in 2017.

 He represented his country at the 2013 World Championships in Athletics.

 He is the 2014 Asian Games champion.

 At the East Asian Games he was the runner-up in 2009 and winner in 2013.

 He is a two-time Chinese champion (2012 and 2013) and was the winner of the 2013 National Games of China.
</item 3>

<item 4>
Elaine Schreiber
Elaine Annette Schreiber (4 June 1939 – 11 June 2017) was an Australian Paralympic table tennis player and athlete.

 She contracted poliomyelitis as a child.

 At the 1964 Tokyo Games, she won a gold medal in the women's club throw A event, a silver medal in the women's javelin A event, and a bronze medal in the
women's singles B event.

 At the 1968 Tel Aviv Games, she won a silver medal in the women's doubles C event with Marion O'Brien; she also competed but did not win any medals in athletic
events at the 1968 games.

 She participated without winning medals in athletics events at both the 1972 Heidelberg and 1976 Toronto Games, and also participated in table tennis at the
latter games.
</item 4>

<item 5>
Daniel Ståhl
Daniel Ståhl (born 27 August 1992) is a Swedish athlete specialising in the discus throw.

 He competed at the 2015 World Championships in Beijing finishing fifth.

 In 2016, he competed at the European Championships, where he finished fifth.

 Daniel also competed at the Olympic Games in Rio de Janeiro the same year, where he failed to qualify for the final.

 Just a couple of weeks following his failure in Rio, Daniel competed at the Swedish Championships in Sollentuna.

 Not only did he win the discus throw on a new personal best 68.72 metres, it was also the new world leading throw of 2016, surpassing Christoph Harting's 68.37
metres from the Rio Olympics final.

 By the end of the year, it remained the number one throw in 2016.

 The day before, Daniel had also won the shot put on a new personal best 19.38 metres.
</item 5>

<item 6>
Marion O'Brien
Marion O'Brien is an Australian Paralympic table tennis player and athlete.

 At the 1964 Tokyo Games, she won a gold medal in the women's doubles C event with Daphne Ceeney, a silver medal in the women's javelin C event, and a bronze
medal in the women's singles C event.

 At the 1968 Tel Aviv Games, she won a silver medal in the women's doubles C event with Elaine Schreiber, and a bronze medal in the women's slalom C event.
</item 6>

<item 7>
Liu Ailing
Liu Ailing (; born June 2, 1967) is a Chinese former footballer who played for the China national team at the 1991, 1995 and 1999 editions of the FIFA Women's
World Cup.

 She won a silver medal at the 1996 Atlanta Olympics and participated at the 2000 Sydney Olympics.

 A playmaking midfielder, she played professional club football in Japan and the United States.
</item 7>

<item 8>
John Lindsay (Paralympian)
At the 2004 Athens Games, he came seventh in the first round of the Men's 100 m T53 event and sixth in the third round of the Men's 200 m T53 event.

 He was an Australian Institute of Sport scholarship holder in 1995 and 2000.
</item 8>

<item 9>
Sinimole Paulose
Sinimol Paulose (born 24 June 1983) is an Indian middle distance runner.

 Her favorite events are 800 metres and 1500 metres.

 In 2009, she received Arjuna Award for her contribution to the Indian athletics.

 Sinimol was born in Piravom in Ernakulam district of Kerala state.

 She represented India at Beijing Olympics.
</item 9>

<item 10>
Caster Semenya
Mokgadi Caster Semenya Bronze OIB (born 7 January 1991) is a South African middle-distance runner and 2016 Olympic gold medallist.

 Semenya won gold in the women's 800 metres at the 2009 World Championships with a time of 1:55.45 and at the 2017 World Championships in her new personal best,
1:55.16.

 Semenya also won silver medals at the 2011 World Championships and the 2012 Summer Olympics, both in the 800 metres.

 She was the winner of the gold medal in the 800 metre event at the 2016 Summer Olympics.
</item 10>

<item 11>
Lee–Lin rivalry
They have contested in many major tournament finals and are currently the only two badminton singles players who have contested in two Olympic finals where Lin
Dan won both of the time.

 They have also contested two BWF World Championships finals and one Asian Games final where all matches were very close hard fought 3 setters and won by Lin
Dan.

 There 2011 World Badminton Championship match widely touted as one of the greatest badminton matches of all the time.

 In the semi-finals of the 2016 Rio Olympics, most possibly the last Olympic Games of both athletes' careers, Lee Chong Wei won against Lin Dan, for the first
time on the Olympic stage, making Lee the second shuttler in any discipline of the sport in history to reach 3 consecutive finals after Fu Haifeng who had
achieved the feat a few hours earlier in the men doubles.

 The two players exchanged a special moment in their rivalry and exchanged shirts as they exited the court.

 The 2016 Rio Games marks an end in the badminton era dominated by Lee and Lin.
</item 11>

<item 12>
Daniel Ståhl
In June 2017, Ståhl managed a throw of 71.29 metres in Sollentuna, setting a new personal best and improving the Swedish record set in 1984 by Rickard Bruch by
three centimetres.

 Ståhl's throw was the farthest discus throw in the world for four years.
</item 12>

<item 13>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 13>

<item 14>
Pavel Lyzhyn
Pavel Kanstantsinavich Lyzhyn (Belarusian: Павел Канстанцінавіч Лыжын, Pavieł Łyžyn , born 24 March 1981 in Vysokaye) is a Belarusian shot putter.

 His personal best throw is 21.21 metres from 2010.

 He threw a personal best throw of 20.98 metres at the 2008 Olympics in Beijing which originally translated into a fourth place, just 5 cm short of the bronze
medal winner and 11 cm short of the silver.

 However, on 25 November 2016 the IOC disqualified him from the 2008 Olympic Games and struck his results from the record for failing a drugs test in a
re-analysis of his doping sample from 2008.
</item 14>

<item 15>
Luan Zhili
Luan Zhili (born 6 January 1973) is a female discus thrower from PR China.

 She finished ninth at the 1997 World Championships and won the 1998 Asian Games, the latter in a personal best throw of 63.43 metres.

 The Chinese, and Asian, record is currently held by Xiao Yanling with 71.68 metres.
</item 15>

<item 16>
Powerlifting at the 2015 Pacific Games
Powerlifting at the 2015 Pacific Games was held from 9–10 July 2015 in the Sir John Guise Indoor Power Dome at Port Moresby, Papua New Guinea.

 The host nation Papua New Guinea was the dominant team, particularly in the women's divisions where it claimed six of the seven possible gold medals.

 Nauru was the strongest team in the men's divisions, winning four of the eight weight categories.

 Telupe Iosefa received the first ever gold medal won by Tuvalu at the Pacific Games in the 120 kg male division.
</item 16>

<item 17>
Anne Tran
Anne Tran (born 27 April 1996) is a French female badminton player.

 In 2013, she won French National Badminton Championships in women's doubles event with her partner Delphine Lansac.

 In the same year, she won silver medal at the European Junior Badminton Championships in mixed team event, then in 2015 she won silver medal in girls' doubles
and bronze medal in mixed doubles events.
</item 17>

<item 18>
Athletics at the 2002 Asian Games
Athletics was contested from October 7 to October 14 at the 2002 Asian Games in Busan Asiad Main Stadium, Busan, South Korea.

 A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.

 Afghanistan, Bhutan, Brunei, Laos and Maldives were the only nations without a representative in the events.
</item 18>

<item 19>
John Lindsay (Paralympian)
That year, he had a Victorian Institute of Sport scholarship.

 He was also working as a fitness instructor in 1992, held world records in the 100 m and 200 m events, and was ranked 6th in the world in the 400 m.

 He won a gold medal in the men's athletics 100 m T52 event at the 1996 Summer Paralympics with a time of 15.22, a silver medal in the 200 m T52 event with a
time of 27.38, and a bronze medal in the 400 m T52 event with a time of 52.93.

 At the 2000 Sydney Games, he won a gold medal in the Men's 100 m T53 event, a silver medal as part of the Men's 4x100 m Relay T54 team, and a bronze medal in
the Men's 200 m T53 event; he was also part of the Men's 4x400 m Relay T54 team, which was the only one to qualify in its heat, but it did not make it to the
finals.
</item 19>

<item 20>
Masayoshi Yamamoto
Masayoshi Yamamoto (Japanese: 山本 雅賢) is a Japanese male artistic gymnast, representing his nation at international competitions.

 He won the gold medal in the Pommel horse event at the 2014 Asian Games in Incheon, South Korea.
</item 20>
=== END ITEM id=1da7e19a8a15c641 ===

=== ITEM id=7267647095f83526 ===
Gold sentences and facts:
Sentence 0: His roles continued in the 1990s with the TV series Cracker ( 1993 -- 1996 , returning in 2006 for a one - off special ) , in which he starred as forensic psychologist Dr. Edward `` Fitz '' Fitzgerald . The role won him three BAFTA awards . Roles in bigger films followed ; the James Bond films GoldenEye ( 1995 ) and The World Is Not Enough ( 1999 ) , a supporting role in From Hell ( 2001 ) , as well as half - giant Rubeus Hagrid in the Harry Potter films ( 2001 -- 2011 ) . J.K. Rowling , author of the Harry Potter series , had Coltrane at the top of her list to play Hagrid and , when asked whom she would like to see in the role , responded `` Robbie Coltrane for Hagrid '' in one quick breath . There is also an unnamed 8ft actor who stands in for the 6ft 1in Coltrane in some scenes .
  Fact 0.0: His roles continued in the 1990s.
  Fact 0.1: He appeared in the TV series Cracker from 1993 to 1996.
  Fact 0.2: He returned to the TV series Cracker in 2006 for a one-off special.
  Fact 0.3: In Cracker he starred as forensic psychologist Dr. Edward "Fitz" Fitzgerald.
  Fact 0.4: The role in Cracker won him three BAFTA awards.
  Fact 0.5: Roles in bigger films followed.
  Fact 0.6: He appeared in the James Bond film GoldenEye (1995).
  Fact 0.7: He appeared in the James Bond film The World Is Not Enough (1999).
  Fact 0.8: He had a supporting role in From Hell (2001).
  Fact 0.9: He played half-giant Rubeus Hagrid in the Harry Potter films from 2001 to 2011.
  Fact 0.10: J.K. Rowling, author of the Harry Potter series, had him at the top of her list to play Hagrid.
  Fact 0.11: When asked whom she would like to see in the role, Rowling responded "Robbie Coltrane for Hagrid" in one quick breath.
  Fact 0.12: An unnamed 8ft actor stands in for the 6ft 1in Coltrane in some scenes.
Sentence 1: Robbie Coltrane OBE Coltrane in April 2007 Anthony Robert McMillan ( 1950 - 03 - 30 ) 30 March 1950 ( age 67 ) Rutherglen , South Lanarkshire , Scotland Nationality British Alma mater University of Edinburgh Occupation Actor , Author Years active 1979 -- present Height 6 ft 1 in ( 185 cm ) Spouse ( s ) Rhona Gemmell ( m . 1999 -- 2003 ) Children
  Fact 1.0: Robbie Coltrane holds the OBE honour.
  Fact 1.1: A photo caption shows Coltrane in April 2007.
  Fact 1.2: Coltrane's birth name is Anthony Robert McMillan.
  Fact 1.3: Coltrane was born on 30 March 1950.
  Fact 1.4: Coltrane is listed as age 67.
  Fact 1.5: Coltrane was born in Rutherglen, South Lanarkshire, Scotland.
  Fact 1.6: Coltrane's nationality is British.
  Fact 1.7: Coltrane's alma mater is the University of Edinburgh.
  Fact 1.8: Coltrane's occupations are actor and author.
  Fact 1.9: Coltrane has been active as a performer from 1979 to the present.
  Fact 1.10: Coltrane's height is 6 ft 1 in (185 cm).
  Fact 1.11: Coltrane's spouse was Rhona Gemmell, married from 1999 to 2003.
  Fact 1.12: The children field is listed with no value.

Retrieved items:
<item 1>
Harry Potter (film series)
Warner Bros. had initially planned to release the first film over the 4 July 2001 weekend , making for such a short production window that several of the
originally proposed directors had withdrawn themselves from contention . Eventually , due to time constraints , the date was put back to 16 November 2001 .
Casting the roles of Harry , Ron , and Hermione Daniel Radcliffe , Emma Watson , and Rupert Grint at the world premiere of Harry Potter and the Deathly Hallows
-- Part 2 in Trafalgar Square , London on 7 July 2011 . In 2000 , after a seven - month search , lead actor Daniel Radcliffe was discovered by producer David
Heyman and writer Steve Kloves seated just behind them in a theatre . In Heyman 's own words , `` There sitting behind me was this boy with these big blue eyes
. It was Dan Radcliffe . I remember my first impressions : He was curious and funny and so energetic . There was real generosity too , and sweetness . But at
the same time he was really voracious and with hunger for knowledge of whatever kind . ''
</item 1>

<item 2>
Harry Potter (film series)
Retrieved 8 July 2007 . Jump up ^ Brian Linder ( 17 May 2000 ) . `` Bewitched Warner Bros. Delays Potter '' . IGN . Retrieved 8 July 2007 . Jump up ^ ``
Ultimate Edition : Screen Test , Trio Casting and Finding Harry Potter '' . Mugglenet.com . Archived from the original on 23 June 2011 . Retrieved 19 October
2017 . ^ Jump up to : `` Young Daniel gets Potter part '' . BBC Online . 21 August 2000 . Jump up ^ `` Daniel Radcliffe , Rupert Grint and Emma Watson bring
Harry , Ron and Hermione to life for Warner Bros. Pictures ' `` Harry Potter and the Sorcerer 's Stone '' `` . Warner Brothers . 21 August 2000 . Archived from
the original on 14 April 2002 . Retrieved 26 August 2010 . Jump up ^ `` Warner Bros. Studio Tour London - The Making of Harry Potter '' . www.wbstudiotour.co.uk
. Jump up ^ `` Warner Bros.
</item 2>

<item 3>
Robbie Coltrane
Hyde voice Van Helsing Mr. Hyde voice 2005 Harry Potter and the Goblet of Fire Rubeus Hagrid 2006 Stormbreaker The Prime Minister of Europe 2006 Provoked Lord
Edward Foster 2007 Harry Potter and the Order of the Phoenix Rubeus Hagrid 2008 Tale of Despereaux , The The Tale of Despereaux Gregory voice 2008 Brothers
Bloom , The The Brothers Bloom The Curator 2009 Harry Potter and the Half - Blood Prince Rubeus Hagrid 2009 Gooby Gooby voice Harry Potter and the Deathly
Hallows -- Part 1 Rubeus Hagrid 2011 Harry Potter and the Deathly Hallows -- Part 2 Rubeus Hagrid 2012 Brave Lord Dingwall voice Great Expectations Mr.
</item 3>

<item 4>
Harry Potter (film series)
Retrieved 8 July 2007 . Jump up ^ Davidson , Paul ( 15 March 2000 ) . `` Harry Potter Director Narrowed Down '' . IGN . Archived from the original on 6 December
2008 . Retrieved 8 July 2007 . Jump up ^ `` Terry Gilliam bitter about Potter '' . Wizard News . 29 August 2005 . Retrieved 8 July 2007 . ^ Jump up to : Linder
, Bran ( 28 March 2000 ) . `` Chris Columbus to Direct Harry Potter '' . IGN . Archived from the original on 13 January 2008 . Retrieved 8 July 2007 . Jump up ^
Sragow , Michael ( 24 February 2000 ) . `` A Wizard of Hollywood '' . Salon . Retrieved 8 July 2007 . Jump up ^ Linder , Brian ( 30 March 2000 ) . `` Chris
Columbus Talks Potter '' . IGN . Archived from the original on 6 December 2008 . Retrieved 8 July 2007 .
</item 4>

<item 5>
Harry Potter (film series)
My favourite character is Hermione . ' And I think for some weird reason , from that moment on , she sort of trusted me . '' Cast and crew See also : List of
Harry Potter cast members Aside from the three lead actors , other notable cast members include Robbie Coltrane as Rubeus Hagrid , Tom Felton as Draco Malfoy ,
Alan Rickman as Severus Snape , and Dame Maggie Smith as Minerva McGonagall . Richard Harris , who played the role of Professor Albus Dumbledore , died on 25
October 2002 causing the role to be re-cast for the third instalment , Harry Potter and the Prisoner of Azkaban . David Heyman and director Alfonso Cuarón chose
Michael Gambon to portray the character of Dumbledore , which he did for all succeeding films .
</item 5>

<item 6>
Harry Potter (film series)
Notable recurring cast members include Helena Bonham Carter as Bellatrix Lestrange , Warwick Davis as Filius Flitwick , Ralph Fiennes as Lord Voldemort ,
Brendan Gleeson as Alastor Moody , Richard Griffiths as Vernon Dursley , Jason Isaacs as Lucius Malfoy , Gary Oldman as Sirius Black , Fiona Shaw as Petunia
Dursley , Timothy Spall as Peter Pettigrew , David Thewlis as Remus Lupin , Emma Thompson as Sybill Trelawney , Mark Williams as Arthur Weasley , and Julie
Walters as Molly Weasley . The series has seen many returning crew members from various departments , including Tim Burke , visual effects supervisor ; Peter
Doyle , digital film colourist ; Nick Dudman , make - up and creature effects designer ; David Holmes , stunt double ; Amanda Knight , make - up artist ;
Stephenie McMillan , set designer ; Greg Powell , stunt coordinator ; Jany Temime , costume designer ; and Fiona Weir , casting director . Set design The Hall
of Christ Church in Oxford , England , the inspiration for the studio film set of The Great Hall of Hogwarts . The production designer for all eight films is
Stuart Craig .
</item 6>

<item 7>
Harry Potter (film series)
2001 ) The Chamber of Secrets ( 2002 ) The Prisoner of Azkaban ( 2004 ) The Goblet of Fire ( 2005 ) The Order of the Phoenix ( 2007 ) The Half - Blood Prince (
2009 ) The Deathly Hallows -- Part 1 ( 2010 ) The Deathly Hallows -- Part 2 ( 2011 ) Music The Philosopher 's Stone The Chamber of Secrets The Prisoner of
Azkaban The Goblet of Fire The Order of the Phoenix The Half - Blood Prince The Deathly Hallows -- Part 1 The Deathly Hallows -- Part 2 Related Cast members
Production of The Deathly Hallows Characters Main Harry Potter Ron Weasley Hermione Granger Lord Voldemort Albus Dumbledore Severus Snape Rubeus Hagrid Draco
Malfoy Supporting Ginny Weasley Fred and George Weasley Hogwarts staff Order of the Phoenix Dumbledore 's Army Death Eaters Fictional universe Hogwarts Magic
Magical creatures Magical objects Ministry of Magic Muggle Places Potions Quidditch Related works Fantastic Beasts and Where to Find Them Quidditch Through the
Ages The Tales of Beedle the Bard Prequel Pottermore The Cursed Child Hogwarts
</item 7>

<item 8>
Harry Potter (film series)
Radcliffe had already established himself as an actor in the 1999 BBC television production of David Copperfield in which he played the title role 's childhood
years . Heyman persuaded Radcliffe 's parents to allow him to audition for the part of Harry Potter , which involved Radcliffe being filmed . ( This screen test
footage was released via the first set of Ultimate Editions in 2009 . ) Rowling was enthusiastic after viewing Radcliffe 's filmed test , saying she did n't
think there was a better choice for the part of Harry Potter . Also in 2000 , the then unknown British actors Emma Watson and Rupert Grint were selected from
thousands of auditioning children to play the roles of Hermione Granger and Ron Weasley , respectively . Their only previous acting experience was in school
plays . Grint was eleven years old and Watson ten at the time they were cast . Los Angeles Times writer Geoff Boucher , who conducted the above - mentioned
interview with Heyman , added that the casting of the three major roles `` is especially impressive in hindsight .
</item 8>

<item 9>
Robbie Coltrane
J.K. Rowling , author of the Harry Potter series , had Coltrane at the top of her list to play Hagrid and , when asked whom she would like to see in the role ,
responded `` Robbie Coltrane for Hagrid '' in one quick breath . There is also an unnamed 8ft actor who stands in for the 6ft 1in Coltrane in some scenes .
Coltrane has also presented a number of documentary programmes for the British ITV network based around his twin passions for travel and transportation .
Coltrane in a Cadillac ( 1993 ) saw him cross North America from Los Angeles to New York behind the wheel of a 1951 Cadillac Series 62 coupe convertible , a
journey of 3,765 miles ( 6,059 km ) which he completed in 32 days . In 1997 , Coltrane appeared in a series of six programmes under the title Coltrane 's Planes
and Automobiles , in which he extolled the virtues of the steam engine , the diesel engine , the supercharger , the V8 engine , the two - stroke engine , and
the jet engine .
</item 9>

<item 10>
Robbie Coltrane
Retrieved 15 August 2011 . ( Accio Quote ! , the Largest Archive of J.K. Rowling quotes on the web ) Jump up ^ Ezard , John ( 5 June 2002 ) . `` Size means
everything as Harry 's big secret slips out '' . The Guardian . Retrieved 1 October 2016 . Jump up ^ Femia , Will ( 13 November 2001 ) . `` Chat Flashback : The
cinematic debut of Rubeus Hagrid '' . MSNBC . NBC News . Retrieved 1 October 2016 . In real life , I 'm 6'1 '' -- each way pretty well , north and south and
east and west , unfortunately Jump up ^ The Robbie Coltrane Special at the Internet Movie Database Jump up ^ `` The Gruffalo 's Child '' . BBC One . Retrieved
10 December 2011 . External links ( edit ) Wikimedia Commons has media related to Robbie Coltrane .
</item 10>
=== END ITEM id=7267647095f83526 ===

=== ITEM id=b643c6eb6c5364a2 ===
Gold sentences and facts:
Sentence 0: Queen Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of Cambridge , the Prince of Wales 's elder son . Third in line is Prince George , the eldest child of the Duke of Cambridge , followed by his sister , Princess Charlotte and younger brother , Prince Louis . Sixth in line is Prince Henry of Wales , the younger son of the Prince of Wales . Any of the first six in line marrying without the sovereign 's consent would be disqualified from succession .
  Fact 0.0: Queen Elizabeth II is the sovereign.
  Fact 0.1: Charles, Prince of Wales, is the heir apparent to the sovereign, Queen Elizabeth II.
  Fact 0.2: Charles, Prince of Wales, is the eldest son of Queen Elizabeth II.
  Fact 0.3: Prince William, Duke of Cambridge, is next in line for succession after Charles, Prince of Wales.
  Fact 0.4: Prince William is the elder son of the Prince of Wales.
  Fact 0.5: Prince George is third in line for succession.
  Fact 0.6: Prince George is the eldest child of the Duke of Cambridge.
  Fact 0.7: Princess Charlotte follows Prince George in the line of succession.
  Fact 0.8: Princess Charlotte is the sister of Prince George.
  Fact 0.9: Prince Louis is the younger brother of Prince George.
  Fact 0.10: Prince Henry of Wales is sixth in line for succession.
  Fact 0.11: Prince Henry of Wales is the younger son of the Prince of Wales.
  Fact 0.12: Any of the first six in line to the throne who marries without the sovereign's consent would be disqualified from succession.

Retrieved items:
<item 1>
Succession to the British throne
3 : `` A person who ( when the person marries ) is one of the 6 persons next in the line of succession to the Crown must obtain the consent of Her Majesty
before marrying . '' Jump up ^ Most sources , including Whitaker 's Almanack , exclude her as a confirmed Catholic , but Debrett 's includes her in line . Jump
up ^ Albert and Leopold Windsor were listed on The Official Website of the British Monarchy until 2015 and in the 2013 edition of Whitaker 's Almanack as
following Estella Taylor ( b 2004 ) and eligible to succeed ; MSN News , Debrett 's and Whitaker 's Almanack 2015 lists them after Lady Amelia Windsor and
before Lady Helen Taylor . They were baptised as Catholics , and are not listed in line in editions of Whitaker 's earlier than 2012 . Jump up ^ Neither the
Legitimacy Act 1926 nor the Legitimacy Act 1959 changed the Law of Succession . Jump up ^ Per the His Majesty 's Declaration of Abdication Act 1936 .
</item 1>

<item 2>
Succession to the British throne
`` ... And Lastly that after the Decease of Her Present Majesty ( whom God long preserve ) the Soveraign succeeding to her in the Royal Government of the
Kingdom of Great Britain shall in all time comeing at his or her accession to the Crown Swear and Subscribe That they shall inviolably maintain and preserve the
foresaid settlement of the True Protestant Religion with the Government Worship Discipline Right and Priviledges of this Church as above established by the Laws
of this Kingdom in prosecution of the Claim of Right ... '' Jump up ^ Regency Act 1937 , section 1 ( 2 ) Jump up ^ `` Coronation '' . Official website of the
British Monarchy . Retrieved 7 May 2016 . Sources ( edit ) Blackstone , William ( 1765 ) . `` Chapter 3 : Of The King , and His Title '' . Commentaries on the
Laws of England , Vol. 1 . Oxford : Clarendon Press . Bogdanor , Vernon ( 1995 ) . The Monarchy and the Constitution . Oxford : Clarendon Press .
</item 2>

<item 3>
Succession to the British throne
Each of those countries has the same person as monarch and the same order of succession . In 2011 , the prime ministers of the realms agreed unanimously to
adopt a common approach to amending the rules on the succession to their respective Crowns so that absolute primogeniture would apply for persons born after the
date of the agreement , instead of male - preference primogeniture , and the ban on marriages to Roman Catholics would be lifted , but the monarch would still
need to be in communion with the Church of England . After the necessary legislation had been enacted in accordance with each realm 's constitution , the
changes took effect on 26 March 2015 . Contents ( hide ) 1 Current line of succession 2 History 2.1 England 2.2 Scotland 2.3 After the union of the crowns 2.3.
1 Stuarts 2.3.
</item 3>

<item 4>
Succession to the British throne
In February 1952 , on her accession , Elizabeth II was proclaimed as sovereign separately throughout her realms . In October 2011 , the heads of government of
all 16 realms agreed unanimously at a meeting held in Perth , Australia , to proposed changes to the royal succession laws that would see the order of
succession for people born after 28 October 2011 governed by absolute primogeniture -- wherein succession passes to an individual 's children according to birth
order , regardless of gender -- instead of male - preference primogeniture . They also agreed to lift a ban on those who marry Roman Catholics . The ban on
Catholics themselves was retained to ensure that the monarch would be in communion with the Church of England . The changes came into effect across the
Commonwealth realms on 26 March 2015 , after legislation was made according to each realm 's constitution . Following the changes coming into effect , the
positions of the first 27 in line remained unchanged , including Princess Anne and her children and grandchildren , until the birth of Princess Charlotte of
Cambridge on 2 May 2015 .
</item 4>

<item 5>
Succession to the British throne
This exclusion is not affected by changes subsequent to the Perth Agreement . History ( edit ) This section needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to
remove this template message ) The current succession law in the United Kingdom evolved from succession law in both England and Scotland . Originally in both
countries , there were no fixed rules governing succession to the throne . The individual could have relied on inheritance , statute , election ( by Parliament
or by another body ) , nomination ( by a reigning sovereign in his or her will ) , conquest or prescription ( de facto possession of the Crown ) . It was often
unclear which of these bases should take precedence ; often , the outcome depended not on the legal strength of the claims , but on the political or military
power of the claimants . However , over time , the default rule became male primogeniture : later monarchs coming to the throne by exception to this rule went
to great lengths to explain and justify going against these rules , and to prove their rivals illegitimate . Eventually , Parliament asserted control of
succession .
</item 5>

<item 6>
Succession to the British throne
Succession to the British throne - wikipedia Succession to the British throne This is the latest accepted revision , reviewed on 27 April 2018 . Jump to :
navigation , search The Sovereign 's Throne in the House of Lords , from which the speech is delivered at State Openings of Parliament Succession to the British
throne is determined by descent , gender ( for people born before October 2011 ) , legitimacy , and religion . Under common law , the Crown is inherited by a
sovereign 's children or by a childless sovereign 's nearest collateral line . The Bill of Rights 1689 and the Act of Settlement 1701 , restrict succession to
the throne to the legitimate Protestant descendants of Sophia of Hanover that are in `` communion with the Church of England '' . Spouses of Roman Catholics
were disqualified from 1689 until the law was amended in 2015 . Protestant descendants of those excluded for being Roman Catholics are eligible . Queen
Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of
Cambridge , the Prince of Wales 's elder son .
</item 6>

<item 7>
Succession to the British throne
Jane was also originally excluded on the premise that no woman could reign over England . Nonetheless , the will , which originally referred to Jane 's heirs -
male , was amended to refer to Jane and her heirs - male . Upon Edward VI 's death in 1553 , Jane was proclaimed Queen of England and Ireland . She was not
universally recognised and after nine days she was overthrown by the popular Mary . As Henry VIII 's will had been approved by an Act of Parliament in 1544 ,
Edward 's contravening will was unlawful and ignored . Mary was succeeded by her half - sister , Elizabeth , who broke with the precedents of many of her
predecessors , and refused to name an heir . Whilst previous monarchs ( including Henry VIII ) had specifically been granted authority to settle uncertain
successions in their wills , the Treasons Act 1571 asserted that Parliament had the right to settle disputes , and made it treason to deny Parliamentary
authority . Wary of threats from other possible heirs , Parliament further passed the Act of Association 1584 , which provided that any individual involved in
attempts to murder the Sovereign would be disqualified from succeeding .
</item 7>

<item 8>
Succession to the British throne
After Mary II died in 1694 , her husband continued to reign alone until his own death in 1702 . The line of succession provided for by the Bill of Rights was
almost at an end ; William and Mary never had any children , and Princess Anne 's children had all died . Therefore , Parliament passed the Act of Settlement .
The Act maintained the provision of the Bill of Rights whereby William would be succeeded by Princess Anne and her descendants , and thereafter by his own
descendants from future marriages . The Act , however , declared that they would be followed by James I & VI 's granddaughter Sophia , Electress Dowager of
Hanover ( the daughter of James 's daughter Elizabeth Stuart ) , and her heirs . As under the Bill of Rights , non-Protestants and those who married Roman
Catholics were excluded . Electress Sophia of Hanover ( 1630 -- 1714 ) Upon William 's death , Anne became Queen of England , Scotland and Ireland . Because the
Parliament of England settled on Sophia as Anne 's heir - presumptive without consulting Scottish leaders , the Estates of Scotland retaliated by passing the
Scottish Act of Security .
</item 8>

<item 9>
Succession to the British throne
The first to be affected by the changes , on the day they came into effect in March , were the children of Lady Davina Lewis -- her son Tāne ( born 2012 ) and
her daughter Senna ( born 2010 ) -- who were reversed in the order of succession , becoming 29th and 28th in line respectively . Current rules ( edit ) The Bill
of Rights and the Act of Settlement ( restated by the Acts of Union ) still govern succession to the throne . They were amended in the United Kingdom by the
Succession to the Crown Act 2013 , which was passed mainly `` to make succession to the Crown not depend on gender '' and `` to make provision about Royal
Marriages '' ( according to its long title ) , thereby implementing the Perth Agreement in the UK and in those realms that , by their laws , have as their
monarch automatically whoever is monarch of the UK . Other realms passed their own legislation . Anyone ineligible to succeed is treated as if they were `` dead
'' . That individual 's descendants are not also disqualified , unless they are personally ineligible .
</item 9>

<item 10>
Succession to the British throne
Edward died childless in 1972 . Edward 's abdication was `` a demise of the Crown '' ( in the words of the Act ) , and the Duke of York , his brother who was
then next in the line , immediately succeeded to the throne and to its `` rights , privileges , and dignities '' , taking the regnal name George VI . He in turn
was succeeded in 1952 by his own elder daughter , Elizabeth II . By that time the monarch of the United Kingdom no longer reigned in the greater part of Ireland
( which had become a republic in 1949 ) , but was the monarch of a number of independent sovereign states ( Commonwealth realms ) . Commonwealth realms ( edit )
Further information : Perth Agreement Elizabeth II at her coronation in 1953 , passing to the left of the Coronation Chair Each of the Commonwealth realms has
the same person as monarch and , to maintain that arrangement , they have agreed to continue the same line of succession ; some realms do so through domestic
succession laws , while others stipulate whoever is monarch of the United Kingdom will also be monarch of that realm .
</item 10>
=== END ITEM id=b643c6eb6c5364a2 ===
