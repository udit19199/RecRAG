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

=== ITEM id=25e641ea1213952c ===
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
Author surrogate Characters which are based on authors , usually to support their personal views . Sometimes an intentionally or unintentionally idealized
version of them . A variation is the Mary Sue or Gary Stu , which primarily serves as an idealized self - insertion . Socrates in the writings of Plato . Plato
never speaks in his own voice in his dialogues . In the Second Letter , it says , `` no writing of Plato exists or ever will exist , but those now said to be
his are those of a Socrates become beautiful and new '' . Breaking the fourth wall An author or character addresses the audience directly ( also known as direct
address ) . This may acknowledge to the reader or audience that what is being presented is fiction , or may seek to extend the world of the story to provide the
illusion that they are included in it . The characters in Sesame Street often break the fourth wall when they address their viewers as part of the ongoing
storyline , which is possible because of the high level of suspension of belief afforded by its audience -- children . The American political drama show House
of Cards also uses this technique frequently to let the viewers know what the main character Frank Underwood is thinking and planning .
</item 1>

<item 2>
List of narrative techniques
Rape : A Love Story . Stream of consciousness The author uses narrative and stylistic devices to create the sense of an unedited interior monologue ,
characterized by leaps in syntax and punctuation that trace a character 's fragmentary thoughts and sensory feelings . The outcome is a highly lucid perspective
with a plot . Not to be confused with free writing . An example is Ulysses . At one point Leopold Bloom saunters through Dublin musing on `` Pineapple rock ,
lemon platt , butter scotch . A sugar - sticky girl shovelling scoopful of creams for a Christian brother . Some school treat . Bad for their tummies . '' Third
- person narration A text written as if by an impersonal narrator who is not affected by the events in the story . Can be omniscient or limited , the latter
usually being tied to a specific character , a group of characters , or a location . A Song of Ice and Fire is written in multiple limited third - person
narrators that change with each chapter . The Master and Margarita uses an omniscient narrator .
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
Personification Using comparative metaphors and similes to give living characteristics to abstract concepts and non-human entities Taken from Act I , Scene II
of Romeo and Juliet : `` When well - appareled April on the heel / Of limping winter treads . '' References ( edit ) Jump up ^ Orehovec , Barbara ( 2003 ) .
Revisiting the Reading Workshop : A Complete Guide to Organizing and Managing an Effective Reading Workshop That Builds Independent , Strategic Readers (
illustrated ed . ) . Scholastic Inc. p. 89 . ISBN 0439444047 . Jump up ^ Demchick , Harrison ( 2013 - 09 - 26 ) . `` Techniques and Tension in Breaking Bad '' .
Huffington Post . Retrieved 2017 - 11 - 14 . Jump up ^ `` Literature Glossary - Defamiliarization '' . www.shmoop.com . Retrieved 2017 - 11 - 14 . Jump up ^ ``
Allegory Examples '' . YourDictionary . Retrieved 2017 - 11 - 14 .
</item 4>

<item 5>
Stranger Things
As casting was started immediately after Netflix greenlit the show , and prior to the scripts being fully completed , this allowed some of the actor 's takes on
the roles to reflect into the script . The casting of the young actors for Will and his friends had been done just after the first script was completed , and
subsequent scripts incorporated aspects from these actors . The brothers said Modine provided significant input on the character of Dr. Brenner , whom they had
not really fleshed out before as they considered him the hardest character to write for given his limited appearances within the narrative . In October 2016 ,
it was announced that Schnapp and Keery had been promoted to the main cast for the second season , after each recurring in the first season , and that Sadie
Sink and Dacre Montgomery would join the main cast as Max and Billy , respectively . Ryder , Harbour , Wolfhard , Brown , Matarazzo , McLaughlin , Dyer and
Heaton also return for the season . Sean Astin as Bob Newby and Paul Reiser as Sam Owens are also part of the main cast in the season .
</item 5>

<item 6>
Drawing
The exterior is termed the negative space , and can be as important in the representation as the figure . Objects placed in the background of the figure should
appear properly placed wherever they can be viewed . A study is a draft drawing that is made in preparation for a planned final image . Studies can be used to
determine the appearances of specific parts of the completed image , or for experimenting with the best approach for accomplishing the end goal . However a well
- crafted study can be a piece of art in its own right , and many hours of careful work can go into completing a study . Process ( edit ) A person drawing the
Barberini Faun in Munich Individuals display differences in their ability to produce visually accurate drawings . A visually accurate drawing is described as
being `` recognized as a particular object at a particular time and in a particular space , rendered with little addition of visual detail that can not be seen
in the object represented or with little deletion of visual detail '' . Investigative studies have aimed to explain the reasons why some individuals draw better
than others .
</item 6>

<item 7>
List of narrative techniques
This technique frequently occurs within a poetic line grammatically connected to the end of the previous line by enjambment . E.g. , in `` Know then thyself . ‖
Presume not God to scan . '' Distancing effect Deliberately preventing the audience from identifying with characters in order to let them be coolly scrutinized
. Popularized by 20th century playwright Bertolt Brecht . Dramatic visualization Representing an object or character with abundant descriptive detail , or
mimetically rendering gestures and dialogue to make a scene more visual or imaginatively present to an audience . This technique appears at least as far back as
the Arabian Nights . Euphuism An artificial , highly elaborate way of writing or speaking . Named from Euphues ( 1579 ) the prose romance by John Lyly . `` Is
it not far better to abhor sins by the remembrance of others ' faults , than by repentance of thine own follies ? '' ( Euphues , 1 , lecture by the wise
Neapolitan ) Hyperbole Exaggeration used to evoke strong feelings or create an impression which is not meant to be taken literally .
</item 7>

<item 8>
List of narrative techniques
See also repetitive designation and Chekhov 's gun A narration might begin with a male character who has to break up a schoolyard fight among some boys who are
vying for the attention of a girl , which was introduced to foreshadow the events leading to a dinner time squabble between the character and his twin brother
over a woman , whom both are courting at the same time . Frame story , or a story within a story A main story that hatches a linking series of shorter stories .
Early examples include Panchatantra , Kalila and Dimna , Arabian Nights , and The Decameron . More modern examples are Brian Jacques 's 1999 The Legend of Luke
and Ramsay Wood 's 2011 Kalila and Dimna update , subtitled Fables of Conflict and Intrigue . Framing device A single action , scene , event , setting , or any
element of significance at the beginning and end of a work . The use of framing devices allows frame stories to exist . In Arabian Nights , Scheherazade , the
newly wed wife to the King , is the framing device .
</item 8>

<item 9>
List of narrative techniques
Sally could no longer hide her secret . Her pregnant belly was bigger than the planet on which she stood . Imagery Forming mental images of a scene using
descriptive words , especially making use of the human senses . The same as sensory detail . When the boots came off his feet with a leathery squeak , a smell
of ferment and fish market immediately filled the small tent . The skin of his toes were red and raw and sensitive . The malodorous air was so toxic he thought
he could almost taste his toes . Leitwortstil Purposefully repeating words that usually express a motif or theme important to the story . This dates back at
least to the Arabian Nights . Metonymy Word or phrase in a figure of speech in which a noun is referenced by something closely associated with it , rather than
explicitly by the noun itself . This is not to be confused with synecdoche , in which a part of the whole stands for the thing itself . Metonomy : The boxer
threw in the towel . Synecdoche : She gave her hand in marriage .
</item 9>

<item 10>
Drawing
This reproduces the effect of atmospheric haze , and cause the eye to focus primarily on objects drawn in the foreground . Chiaroscuro study drawing by William
- Adolphe Bouguereau Artistry ( edit ) The composition of the image is an important element in producing an interesting work of artistic merit . The artist
plans element placement in the art to communicate ideas and feelings with the viewer . The composition can determine the focus of the art , and result in a
harmonious whole that is aesthetically appealing and stimulating . The illumination of the subject is also a key element in creating an artistic piece , and the
interplay of light and shadow is a valuable method in the artist 's toolbox . The placement of the light sources can make a considerable difference in the type
of message that is being presented . Multiple light sources can wash out any wrinkles in a person 's face , for instance , and give a more youthful appearance .
In contrast , a single light source , such as harsh daylight , can serve to highlight any texture or interesting features . When drawing an object or figure ,
the skilled artist pays attention to both the area within the silhouette and what lies outside .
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
Atticus Finch
This kind of character development , where motivations and ideals between characters , for reasons of plot , are changed is not unusual in the process of
creative writing . Apart from the more progressive depiction of Atticus , the depiction of the town itself , especially the African - American characters , is
also dramatically altered between the two drafts. Real - life comparisons with Lee 's father , Amasa Coleman Lee , have also been made in the two differing
versions of Atticus in that originally Amasa Lee was in favor of segregation but became more liberal later in life , later changing his views to those of
Integration . Tay Hohoff , Lee 's editor , has also been argued to have played a major part in the character development of the novel and particularly Atticus '
liberal transformation . Jonathan Mahler of The New York Times notes in his article The Invisible Hand Behind Harper Lee 's ' To Kill a Mockingbird ' that Ms.
Hohoff , at the same time as she was guiding Ms. Lee through the Mockingbird re-write , was working on her own biography of the early - 20th - century New York
activist and humanist John Lovejoy Elliot .
</item 12>

<item 13>
Drawing
A similar effect can be achieved by drawing different tones close together . A light edge next to a dark background stands out to the eye , and almost appears
to float above the surface . Form and Proportion ( edit ) Proportions of the human body Measuring the dimensions of a subject while blocking in the drawing is
an important step in producing a realistic rendition of the subject . Tools such as a compass can be used to measure the angles of different sides . These
angles can be reproduced on the drawing surface and then rechecked to make sure they are accurate . Another form of measurement is to compare the relative sizes
of different parts of the subject with each other . A finger placed at a point along the drawing implement can be used to compare that dimension with other
parts of the image . A ruler can be used both as a straightedge and a device to compute proportions . Variation of proportion with age When attempting to draw a
complicated shape such as a human figure , it is helpful at first to represent the form with a set of primitive volumes . Almost any form can be represented by
some combination of the cube , sphere , cylinder , and cone .
</item 13>

<item 14>
List of narrative techniques
If it 's not going to be fired , it should n't be hanging there . '' -- Anton Chekhov Unreliable narrator The narrator of the story is not sincere , or
introduces a bias in their narration and possibly misleads the reader , hiding or minimizing events , characters , or motivations . An example is The Murder of
Roger Ackroyd . The novel includes an unexpected plot twist at the end of the novel . In the last chapter , Sheppard describes how he was an unreliable narrator
. Perspective ( edit ) Name Definition Example Audience surrogate A character who expresses the questions and confusion of the audience , with whom the audience
can identify . Frequently used in detective fiction and science fiction , where the character asks a central character how he or she accomplished certain deeds
, for the purpose of inciting that character to explain ( for the curious audience ) his or her methods , or a character asking a relatively educated person to
explain what amounts to the backstory . Dr Watson in the Sherlock Holmes stories . Scott Evil , played by Seth Green , son of Dr. Evil on the Austin Powers
movies . Author surrogate Characters which are based on authors , usually to support their personal views .
</item 14>

<item 15>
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
</item 15>

<item 16>
List of narrative techniques
29 . ISBN 1 - 134 - 50341 - 5 . Jump up ^ Heath , Peter ( May 1994 ) , `` Reviewed work ( s ) : Story - Telling Techniques in the Arabian Nights by David
Pinault '' , International Journal of Middle East Studies , Cambridge University Press , 26 ( 2 ) : 358 -- 360 , doi : 10.1017 / s0020743800060633 Jump up ^
Heath ( 1994 ) p. 360 Jump up ^ `` Personification - Examples and Definition of Personification '' . 2013 - 06 - 27 . Retrieved 2016 - 08 - 16 . Narrative
Character Antagonist Antihero Archenemy Character arc Characterization Deuteragonist False protagonist Focal character Foil Protagonist Stock character
Supporting character Tritagonist Narrator Tragic hero Plot Action Backstory Cliché Climax Cliffhanger Conflict Deus ex machina Dialogue Dramatic structure
Exposition Eucatastrophe Foreshadowing Flashback Flashforward Frame story In medias res Pace Plot device Plot twist Poetic justice Reveal Self - fulfilling
prophecy Subplot Trope
</item 16>

<item 17>
List of narrative techniques
As a character , she is telling the `` 1,001 stories '' to the King , in order to delay her execution night by night . However , as a framing device her purpose
for existing is to tell the same 1,001 stories to the reader . MacGuffin A plot device coined by Alfred Hitchcock referring to some goal , desired object , or
other motivator that the protagonist pursues , often with little or no narrative explanation as to why it is considered so important . In Hitchcock 's The 39
Steps the MacGuffin is a mysterious set of `` military secrets . '' No one knows what they are , and in the end they mean almost nothing . For all its power ,
mystery , and danger , The One Ring in Lord of the Rings is a MacGuffin that saves the world . The stuff that dreams are made of . The Maltese Falcon is a
powerful MacGuffin in the film of the same name , a supposedly jewel encrusted black bird which creates the greed which propels every character , even the hero
. In medias res Beginning the story in the middle of a sequence of events .
</item 17>

<item 18>
List of narrative techniques
His parents died protecting him , and when Voldemort tried to cast a killing curse on Harry , it rebounded and took away most of his strength , and gave Harry
Potter a unique ability and connection with the Dark Lord thus marking him as his equal . Story within a story ( Hypodiegesis ) A story told within another
story . See also frame story . In Stephen King 's The Wind Through the Keyhole , of the Dark Tower series , the protagonist tells a story from his past to his
companions , and in this story he tells another relatively unrelated story . Ticking clock scenario Threat of impending disaster -- often used in thrillers
where salvation and escape are essential elements In the TV show `` 24 '' , the main character , Jack Bauer often finds himself interrogating a terrorist who is
caught in order to disarm a bomb . Chekhov 's gun A dramatic principle that requires every element in a narrative to be irreplaceable , with anything else
removed . `` Remove everything that has no relevance to the story . If you say in the first chapter that there is a rifle hanging on the wall , in the second or
third chapter it absolutely must go off .
</item 18>

<item 19>
List of narrative techniques
Particularly popular with Latin American authors like Gabriel García Márquez and Jorge Luis Borges . Elsewhere , Salman Rushdie 's work provides good examples .
Multiperspectivity A narrative that is told from the viewpoints of multiple characters that incorporate various perspectives , emotions , and views from
witnesses or actors to varying particular events or circumstances that might not be felt by other characters in the story . The films of Robert Altman . 2666 by
Roberto Bolano features European literary critics , a Chilean philosophy professor , an African - American journalist , detectives investigating Santa Teresa
murders and an obscure German writer named Benno Von Archimboldi . Pale Fire by Vladimir Nabokov features literature professor John Shade , Charles Kinbote , a
neighbor and colleague of Shade 's and Charles the Beloved , king of Zembla . Kinbote is the ultimate unreliable commentator . Second - person narration A text
written in the style of a direct address , in the second - person . Rape : A Love Story .
</item 19>

<item 20>
List of narrative techniques
The Master and Margarita uses an omniscient narrator . Style ( edit ) See also : Figure of speech Name Definition Example Allegory A symbolic fiction story .
C.S. Lewis 's The Lion , the Witch , and the Wardrobe is a religious allegory with Aslan as Christ and Edmund as Judas . Alliteration Repeating the same letter
or consonant sound at the beginning of adjacent or closely connected words . In the film V for Vendetta the main character performs a couple of soliloquies with
a heavy use of alliteration , e.g. , `` Voilà ! In view , a humble vaudevillian veteran , cast vicariously as both victim and villain by the vicissitudes of
Fate . This visage , no mere veneer of vanity , is a vestige of the vox populi , now vacant , vanished , as the once vital voice of the verisimilitude now
venerates what they once vilified .
</item 20>
=== END ITEM id=25e641ea1213952c ===

=== ITEM id=18e43514903790aa ===
Gold sentences and facts:
Sentence 0: Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995
  Fact 0.0: Mumbai has the Marathi name मुंबई.
  Fact 0.1: Mumbai was previously named Bombay.
  Fact 0.2: Mumbai was renamed in 1995.

Retrieved items:
<item 1>
Renaming of cities in India
Jump up ^ Calcutta : A Cultural and Literary History - Page 3 Krishna Dutta - 2003 `` nationalist stance , like Bombay , which changed its name to Mumbai , or
Madras , which has become the unrecognisable Chennai , Calcutta has preferred a comparatively minor name change , which frankly is a bit of a multicultural
mishmash . '' Jump up ^ `` David Rumsey : Geographical Searching with MapRank Search ( beta ) '' . Rumsey.mapranksearch.com . Retrieved 2012 - 08 - 15 . Jump up
^ Beam , Christopher ( 2006 - 07 - 12 ) . `` How Bombay became Mumbai . - Slate Magazine '' . Slate.com . Retrieved 2012 - 08 - 15 .
</item 1>

<item 2>
Renaming of cities in India
Contents ( hide ) 1 Renaming in local languages 2 Renaming in English 2.1 Change in official English spelling 2.2 Realignment of the official Indian English
name to an alternative local name 2.3 Adoption of name changes in India and overseas 3 Important examples 3.1 States 3.2 Cities 4 Proposed changes 4.1 States
and Union territories 4.2 Towns 5 Need for unification of spelling 6 See also 7 References 8 External links Renaming in local languages ( edit ) In the
post-colonial era , several Indian states ' names were changed . Some of these changes coincided with the States Reorganisation Act of 1956 , a major reform of
the boundaries of India 's states and territories that organised them along linguistic lines . At this time , for example , Travancore - Cochin was renamed
Kerala .
</item 2>

<item 3>
Renaming of cities in India
Jump up ^ `` Goa to become Govapuri '' . Jump up ^ `` Nagaland to be renamed '' . Aaj Tak . Jump up ^
http://www.dailypioneer.com/state-editions/lucknow/allahabad-all-set-to-get-new-name.html Jump up ^ TNN , Dec 18 , 2006 , 02.42 am IST ( 2006 - 12 - 18 ) . ``
Now , Indore to become Indur , Bhopal Bhojpal - The Times of India '' . The Times of India . Retrieved 2010 - 11 - 04 . CS1 maint : Multiple names : authors
list ( link ) Jump up ^ http://www.igovernment.in/opinion/41631/merging-npr-uid?source=igov External links ( edit ) Renaming roads : A ' meaningless ' exercise
12 Cities in Karnataka get a name change India 's Bangalore in name change Shashi Tharror : Becoming Bengaloorued Retrieved from ``
https://en.wikipedia.org/w/index.
</item 3>

<item 4>
Renaming of cities in India
wikipedia.org/w/index.php?title=Renaming_of_cities_in_India&oldid=834034089 '' Categories : Independent India Geographical naming disputes Geographic history of
India Cities and towns in India Geographical renaming Names of places in India Hidden categories : CS1 maint : Multiple names : authors list Use Indian English
from November 2015 All Wikipedia articles written in Indian English Articles containing Hindi - language text Articles containing Tamil - language text Articles
containing Bengali - language text Articles containing Gujarati - language text Articles containing Malayalam - language text Articles containing Marathi -
language text Articles containing Telugu - language text Articles containing Kannada - language text Articles containing Assamese - language text Talk Contents
About Wikipedia Español Français हिन्दी Italiano Svenska Edit links This page was last edited on 3 April 2018 , at 16 : 04 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
Renaming of cities in India
For example , the change of Madras ( Tamil : மதராஸ் Madras ) to Chennai ( Tamil : சென்னை Chennai ) was reflected in many of India 's languages , and
incidentally in English , while the Tamil endonym had always been Chennai and remained unaffected by the change . Renaming in English ( edit ) Change in
official English spelling ( edit ) The renaming of cities is often specifically from English to Indian English in connection with that dialect 's internal
reforms . In other words , the city itself is not actually renamed in the local language , and the local name ( or endonym ) in the indigenous languages of
India does not change , but the official spelling in Indian English is amended . An example is the change from English `` Calcutta '' to English `` Kolkata ''
-- the local Bengali name ( কলকাতা Kôlkata ) did not change . Such changes in English spelling may be in order to better reflect a more accurate phonetic
transliteration of the local name , or may be for other reasons .
</item 5>

<item 6>
Renaming of cities in India
The name changes are not without controversy among Indians . In several instances , the name change represents a struggle between a cosmopolitan elite and a
local , regional - language populace over defining the city in ways that go far beyond a simple change of name . '' Jump up ^ Steven I. Wilkinson Votes and
Violence : Electoral Competition and Ethnic Riots in India 2006 Page 23 `` The BJP proposed in 1990 and 2001 that Ahmedabad be renamed `` Karnavati . '' Hindu ,
June 1 1 , 2001 . Similar proposals have been made to rename Allahabad `` Prayag . '' Jump up ^ Cosmopolitanism - Page 73 Carol A. Breckenridge , Sheldon
Pollock , Homi K. Bhabha - 2002 `` In one sense , the decision to officialise the name Mumbai is part of a widespread Indian pattern of replacing names
associated with colonial rule with names associated with local , national , and regional heroes .
</item 6>

<item 7>
Renaming of cities in India
from Bangalore , respelled in 2007 Belagavi from Belgaum in 2014 Tumakuru from Tumkur in 2014 Hubballi from Hubli in 2014 Shivamogga from Shimoga in 2014
Hosapete from Hospet in 2014 Mysuru from Mysore in 2014 Kalaburagi from Gulbarga in 2014 Chikkamagaluru from Chikmagalur Vijapura from Bijapur in 2014 Ballari
from Bellary in 2014 Mangaluru from Mangalore in 2014 Rajahmahendravaram from Rajahmundry in 2015 Gurugram from Gurgaon in 2016 For others , by state order ,
see list of renamed Indian cities and states . Alappuzha , from Alleppey Guwahati ( Assamese : গুৱাহাটী ) , from Gauhati Indore , from Indhur Kanchipuram from
Kāñci - pura And Conjevaram Kannur , from Cannanore Kollam ,
</item 7>

<item 8>
Renaming of cities in India
Realignment of the official Indian English name to an alternative local name ( edit ) Aside from changes to the official English spellings of local names there
have also been renaming proposals to realign the official name , hence the English name with an alternative local name . Ethnically sensitive examples include
the proposals by the Bharatiya Janata Party ( 1990 , 2001 ) to rename Ahmedabad to Karnavati and Allahabad to Prayag . These two proposals are changes from the
Muslim ( or Mughal ) name to a Hindu native name . These can be represented as a change from Urdu language to Hindi language , but since the two languages are
variants of Hindustani the proposal is effectively a cultural and ethno - religious proposal rather than a linguistic one . Adoption of name changes in India
and overseas ( edit ) Official name changes naturally take place quickly if not immediately in official government sources . Adoption may be slower among the
media in India and abroad , and among Indian authors . Important examples ( edit ) Main article : List of renamed places in India States ( edit ) Travancore -
Cochin → Kerala ( 1 November 1956 ) .
</item 8>

<item 9>
Renaming of cities in India
Renaming of cities in India - Wikipedia Renaming of cities in India Jump to : navigation , search The renaming of cities in India started in 1947 following the
end of the British imperial period . Several changes were politically controversial , and not all proposed changes were implemented . Each had to be approved by
the central government in New Delhi . The renaming of states and territories in India has also taken place , but until recently with actual substantial name
changes in both local language and in English such as the old British state name of Travancore - Cochin to Kerala ( 1956 ) . The most notable recent exceptions
are Indian English spelling - changes of Orissa to Odisha ( March 2011 ) and the Union Territory of Pondicherry ( which includes the City of Pondicherry ) to
Puducherry .
</item 9>

<item 10>
Renaming of cities in India
Many people argue that such confusion can lead to indeterminate and / or unintended consequences See also ( edit ) India portal List of renamed Indian cities
and states Renaming in South Africa References ( edit ) Jump up ^ India and the World Bank : The Politics of Aid and Influence - Page 126 Jason A. Kirk - 2011
`` Orissa ( Note : This state was officially renamed Odisha in March 2011 ) '' Jump up ^ The Hindu Nationalist Movement and Indian Politics , 1925 to the 1990s
. - Page 134 Christophe Jaffrelot 1999 - `` The new state included Madhya Bharat , the Bhopal region , the former Vindhya Pradesh , Mahakoshal and Chhattisgarh
( the last two regions forming the Hindi - speaking parts in the former Madhya Pradesh ; see map , pp. xxii - xxiii ) . '' Jump up ^ Mira Kamdar Planet India :
How the Fastest Growing Democracy Is Transforming ... 2007 Author 's introduction Page xi `` India 's information - technology capital 's new name , should it
be adopted , will mean `` town of boiled beans . ''
</item 10>

<item 11>
Renaming of cities in India
Other changes were only changes in some of the indigenous languages . For example , the renaming of the Madras Presidency to Madras State in 1947 and then Tamil
Nadu in 1969 required non-Tamil speakers to change from an approximation of the British name ( Tamil : மதராஸ் மாகாணம் Madras Presidency , then Madras State
Tamil : மதராஸ் மாநிலம் ) to a native Tamil name ( Tamil : தமிழ்நாடு Tamil Nadu , `` Tamil land '' ) . In general , changes to the local names of cities in the
indigenous languages are less common . However , a change in English may sometimes also be a reflection of changes in other Indian languages other than the
specific local one .
</item 11>

<item 12>
Renaming of cities in India
Slate.com . Retrieved 2012 - 08 - 15 . Jump up ^ ( 1 ) Jump up ^ Deccan Herald : Centre clears change in names of Karna cities , Belgaum now Belagavi Jump up ^
Times of India : Karnataka cities get new names Jump up ^ Temples and legends of Himachal Pradesh - Page 38 Pranab Chandra Roy Choudhury - 1981 `` Mandi takes
the name from Mandavya . The name of the place was first Mandav Nagar and then corrupted into Mandi . '' Jump up ^ Gazetteer of the Nellore District : Brought
Up to 1938 - Page 151 Government Of Madras Staff , Government of Madras - 1942 `` ... of the Ramayana ( 2000 -- 1500 BC ) was a dense jungle , while the town of
Nellore , which came into existence only several centuries later , was known as Simhapuri ( Lion 's town ) , from the supposed existence of lions in the
adjacent forests . '' Jump up ^ `` Goa to become Govapuri '' .
</item 12>

<item 13>
Renaming of cities in India
It is an indigenizing toponymic '' Jump up ^ Reserve Bank of India 's instructions for banks & banking operations Reserve Bank of India 2001 Page 713 `` The new
name `` Mumbai '' should be reflected in both English and Hindi and the change in name is to be brought about in all official communications , name plates ,
sign boards , office seals , rubber stamps , etc . '' Jump up ^ Perveez Mody The Intimate State : Love - Marriage and the Law in Delhi Page 59 - 2008 ``
Throughout this book , I refer to India 's commercial capital as Bombay rather than Mumbai ... I am well aware of the name - change effected by an Act of the
Indian Parliament in 1997 that made the city officially ' Mumbai ' ... It is the same convention I adopt when referring to Calcutta rather than Kolkata . ''
Jump up ^ Pingali Sailaja Indian English Page 16 2009 `` Bombay is now called Mumbai , Madras is now Chennai and Calcutta is Kolkata , in an attempt to
de-anglicise them . In this work , the earlier names are retained since these names were used during the period that we mostly cover . ''
</item 13>

<item 14>
Renaming of cities in India
from Cannanore Kollam , from Quilon Koyilandy , from Quilandi Kozhikode , from Calicut Kumbakonam from ancient name Kudanthai Mayiladuthurai from Mayavaram
ancient name Mayuram Narmada , from Nerbudda Nagaon ( Assamese : নগাওঁ ) , from Nowgong Palakkad , from Palghat Panaji , from Panjim Pune , from Poona
Ramanathapuram , from Ramnad Sagar , from Saugor Shimla , from Simla Thalassery , from Tellicherry Thanjavur , from ancient name Tanjore Thoothukudi , from
Tuticorin Thrissur , from Trichur Tindivanam , from Tinthirivanam Tiruchirapalli , from Trichinopoly and its short form Trichy Tirunelveli , from Tinnevelly
Tiruvallikeni , from Triplicane Udhagamandalam , from Ootacamund and its short form Ooty Viluppuram ,
</item 14>

<item 15>
Renaming of cities in India
from Trivandrum , respelled in 1991 Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995 Kochi ( Malayalam : കൊച്ചി ) , from Cochin , respelled in 1996
Chennai ( Tamil : சென்னை ) , from Madras , renamed in 1996 Kolkata ( Bengali : কলকাতা ) , from Calcutta , respelled in 2001 Kadapa ( Telugu : కడప ) , from
Cuddapah , respelled in 2005 Puducherry ( Tamil : புதுச்சேரி ) , from Pondicherry , renamed in 2006 Bengaluru ( Kannada : ಬೆಂಗಳೂರು ) , from Bangalore ,
</item 15>

<item 16>
Renaming of cities in India
from Ootacamund and its short form Ooty Viluppuram , from Vizhupparaiyar And Vizhimaa Nagaram Varanasi , from Benares Vatakara , from Badagara Virudhachalam ,
from Vriddhachalam ancient name Thirumudhukundram Vijayawada , from Bejawada Visakhapatnam , from Waltair , and before that Vizagapatnam and its short form
Vizag Town names that derive from ancient names : Mandi , derived from Mandav Nagar Nellore , in ancient times Simhapuri Proposed changes ( edit ) Several other
changes have been proposed for states and towns . States and Union territories ( edit ) Goa to Govapuri Kerala to Keralam Nagaland to Naganchi West Bengal to
Bengal Towns ( edit ) Ahmedabad to Karnavati Allahabad to Prayagraj Aurangabad to Sambhajinagar Bhopal to Bhojpal Hyderabad to Bhagyanagar Mahabubabad to
Manukota Mahbubnagar to Palamuru Need for unification of spelling ( edit ) India has various local languages .
</item 16>

<item 17>
Renaming of cities in India
In the early years after Indian independence , many name changes were effected in northern India for English spellings of Hindi place names that had simply been
romanised inconsistently by the British administration -- such as the British spelling `` Jubbulpore , '' renamed `` Jabalpur '' ( जबलपुर ) among the first
changes in 1947 . These changes did not generate significant controversy . More recent and high - profile changes -- including renaming such major cities as
Calcutta to Kolkata -- have generated greater controversy . Since independence , such changes have typically been enacted officially by legislation at local or
national Indian government level , and may or may not then be adopted by the Indian media , particularly the influential Indian press . In the case of smaller
towns and districts which were less notable outside and inside India , and where a well known English name ( or exonym ) could not be said to exist , older
spellings used under British India may not have had any specific legislation other than changes in practice on the romanisation of indigenous Indian language
names .
</item 17>

<item 18>
Renaming of cities in India
At this time , for example , Travancore - Cochin was renamed Kerala . Later state name changes include the reorganisation of Madhya Bharat into Madhya Pradesh
in 1959 ; and the renamings of the Madras State to Tamil Nadu in 1969 , of the Mysore State to Karnataka in 1973 , and of Uttaranchal to Uttarakhand in 2007 .
Name changes have varied with respect to the levels of language at which they have been applied , and also accepted . Some of these local name changes were
changes made in all languages : the immediate local name , and also all India 's other languages . An example of this is the renaming of predominantly Hindi -
speaking Uttaranchal ( Hindi : उत्तराञ्चल ) to a new local Hindi name ( Hindi : उत्तराखण्ड Uttarakhand ) . Other changes were only changes in some of the
indigenous languages .
</item 18>

<item 19>
Renaming of cities in India
Even ( Romanised ) English spellings in long and wide use often vary depending upon which government department or agency uses them . To the point , a few
examples are Quilandy vs. Koyilandy , Canannore vs. Kannur , and Rangiya vs. Rangia . Different departments of the government may have used official spellings
in use at the time , while locations associated with Indian railways mostly maintained British - era spellings . The confusion inherent in such variations has
often resulted in serious consequences like people having two `` different '' addresses ( theoretically designating the same place ) in their official records
leading to legal disputes , or one house having residents of different house addresses due to differing place names .
</item 19>

<item 20>
Renaming of cities in India
Madhya Bharat → Madhya Pradesh ( 1 November 1959 ) Madras State → Tamil Nadu ( 14 January 1969 ) Mysore State → Karnataka ( 1 November 1973 ) Uttaranchal →
Uttarakhand ( 1 January 2007 ) Orissa → Odisha ( 4 November 2011 ) Cities ( edit ) Notable city names that were officially changed by legislation after
independence include : Jabalpur ( Hindi : जबलपुर ) , from Jubbulpore , respelled in 1947 Jajmau ( Hindi : जाजमऊ ) , from Jajesmow , respelled in 1948 Kanpur (
Hindi : कानपुर ) , from Cawnpore , respelled in 1948 Vadodara ( Gujarati : વડોદરા ) , from Baroda , respelled in 1974 Thiruvananthapuram ( Malayalam :
തിരുവനന്തപുരം ) , from Trivandrum ,
</item 20>
=== END ITEM id=18e43514903790aa ===

=== ITEM id=ac71a58e59df81c5 ===
Gold sentences and facts:
Sentence 0:  The name comes from the City of Starachowice, where the factory is located.
  Fact 0.0: The name comes from the City of Starachowice.
  Fact 0.1: The factory is located in the City of Starachowice.
Sentence 1:  It was sold in various countries for many years (not only in the Eastern Bloc; for example it was used by the Yemen Army).
  Fact 1.0: The item was sold in various countries for many years.
  Fact 1.1: The item was sold in countries beyond the Eastern Bloc.
  Fact 1.2: The item was used by the Yemen Army.
Sentence 2: The Eastern Bloc was the group of socialist states of Central and Eastern Europe, generally the Soviet Union and the countries of the Warsaw Pact.
  Fact 2.0: The Eastern Bloc was the group of socialist states of Central and Eastern Europe.
  Fact 2.1: The Eastern Bloc generally included the Soviet Union.
  Fact 2.2: The Eastern Bloc generally included the countries of the Warsaw Pact.

Retrieved items:
<item 1>
Mack Rides
Mack Rides GmbH & Co KG, also known simply as Mack Rides, is a German company that designs and constructs amusement rides.

 Mack Rides in headquartered in Waldkirch, Baden-Württemberg, Germany.

 Mack Rides is one of the world's oldest amusement industry suppliers and builds all kinds of amusement devices including several types of flat rides, dark
rides, log flumes, tow boat rides and roller coasters.

 The family that owns Mack Rides also owns Europa-Park.
</item 1>

<item 2>
Flight and expulsion of Germans (1944–50)
During the later stages of World War II and the post-war period, German citizens and people of German ancestry were expelled from various Eastern European
countries and sent to the remaining territory of Germany and Austria.

 After 1950, some emigrated to the United States, Australia, and other countries from there.

 The areas affected included the former eastern territories of Germany, which were annexed by Poland and the Soviet Union after the war, as well as Germans who
were living within the prewar borders of Poland, Czechoslovakia, Hungary, Romania, Yugoslavia, and the Baltic States.

 The Nazis had made plans—only partially completed before the Nazi defeat—to remove many Slavic and Jewish people from Eastern Europe and settle the area with
Germans.

 The post war expulsion of the Germans formed a major part of the geopolitical and ethnic reconfiguration of Eastern Europe in the aftermath of World War II,
that attempted to create ethnically homogeneous nations within redefined borders.

 Between 1944 and 1948 about 31 million people, including ethnic Germans ('Volksdeutsche') as well as German citizens ('Reichsdeutsche'), were permanently or
temporarily moved from Central and Eastern Europe.
</item 2>

<item 3>
Shaanxi Automobile Group
Shaanxi Automobile Group Co., Ltd. is a Chinese bus and truck manufacturer headquartered in Xi'an, Shaanxi.

 It employs around 23,000 employees.

 It manufactures heavy duty truck, buses (chassis), medium-size heavy truck and heavy duty axles for trucks.

 It utilizes Magna Steyr and MAN SE technologies.

 Its bus chassis are sold under the Eurostar Bus brand.
</item 3>

<item 4>
E-Z Polish Factory
The E-Z Polish Factory is a building designed by Frank Lloyd Wright and is located in Chicago, Illinois, United States.

 Built in 1905, the E-Z Polish Company made polish for shoes and stoves.

 It now serves as practice space for local bands and artists.
</item 4>

<item 5>
Volvo FH
The Volvo FH is a heavy truck range produced by Swedish truck manufacturer Volvo Trucks.

 Introduced in late 1993 as FH12 and FH16, production still continues with the now the second generation of FH range model lineup.

 FH stands for Forward control High entry where numbers denominate engine capacity in litres.

 The FH range is one of the most successful truck series ever having sold more than 400,000 units worldwide.
</item 5>

<item 6>
New York Transportation Company
The New York Transportation Company (originally New York Electrical Vehicle Transportation Company) was a company incorporated in New Jersey in 1899 as the 'New
York Electrical Vehicle Transportation Company' which changed its name to the "New York Transportation Company" in 1902 and was wound up in 1936.

 From 1922 it was controlled by the 'Fifth Avenue Bus Securities Corporation' which was incorporated in Delaware in 1922 which was controlled by The Omnibus
Corporation also incorporated in Delaware.
</item 6>

<item 7>
Volvo Car Gent
Volvo Car Gent (until 2007 known as Volvo Cars Europe Industry N.V.) is an automobile manufacturer located in the port district of Ghent in western Belgium.

 In recent years, the Ghent plant has become the largest Volvo plant in terms of the number of cars produced.

 The company is a wholly owned subsidiary of the Swedish automaker, Volvo Personvagnar AB (Volvo Cars).

 Legally it is part of Volvo Car Belgium NV.

 Its activities comprise welding, painting and final assembly.

 The plant became the only car manufacturing plant in Flanders after Ford Genk closed at the end of 2014.
</item 7>

<item 8>
SAIC-GM-Wuling
SAIC-GM-Wuling Automobile (上汽通用五菱汽车股份有限公司 and abbreviated as SGMW) is a joint venture between SAIC Motor, General Motors, and Liuzhou Wuling Motors Co Ltd.
Based in Liuzhou, Guangxi Zhuang Autonomous Region, in southwestern China, it makes commercial and consumer vehicles sold in China under the Wuling and Baojun
marques, respectively.

 A major mass-volume producer in the Chinese interior, in 2011 SGMW sold 1,286,000 vehicles in China, 1,445,000 in 2012, and aims to sell 2 million cars
annually.

 Its offerings range in price from US$5,000 to US$10,000.
</item 8>

<item 9>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 9>

<item 10>
Pioneer Pekao Investments
Pioneer Pekao is a Polish company managing several investment funds in Poland.

 It is the biggest and first investment funds manager on the Polish market.
</item 10>

<item 11>
Kross SA
Kross is a Polish company within the sports industry that makes bicycles and bicycle frames.

 The company is currently the largest in Poland manufacturing bicycles sold in the Polish market.

 In 2005 the company sold almost 800,000 products, half of which were exported to 35 countries, 30 of which are in Europe.
</item 11>

<item 12>
Daimler AG
Daimler AG (] ) is a German multinational automotive corporation.

 Daimler AG is headquartered in Stuttgart, Baden-Württemberg, Germany.

 As of 2014, Daimler owns or has shares in a number of car, bus, truck and motorcycle brands including Mercedes-Benz, Mercedes-AMG, Smart Automobile, Detroit
Diesel, Freightliner, Western Star, Thomas Built Buses, Setra, BharatBenz, Mitsubishi Fuso, MV Agusta as well as shares in Denza, KAMAZ, Beijing Automotive
Group.

 The luxury Maybach brand was terminated at the end of 2012, but revived in April 2015 as "Mercedes-Maybach" versions of the Mercedes-Benz S-Class and G-Class.

 In 2016 Daimler sold 3.0 million vehicles.

 By unit sales, Daimler is the thirteenth-largest car manufacturer and is the largest truck manufacturer in the world.

 In addition to automobiles, Daimler manufactures buses and provides financial services through its Daimler Financial Services arm.

 The company is a component of the Euro Stoxx 50 stock market index.
</item 12>

<item 13>
Kresy
Kresy Wschodnie or Kresy (] , Eastern Borderlands, or Borderlands) was a region of the Second Polish Republic during the interwar period constituting nearly
half of the territory of the state; where the ethnic Poles, being the largest group, were roughly equal in their number to the size of the national minorities
(with notable exceptions).

 Administratively, the territory of Kresy was composed of voivodeships of Lwów, Nowogródek, Polesie, Stanisławów, Tarnopol, Wilno, Wołyń, and the Białystok.

 Today, these territories are divided between Western Ukraine, Western Belarus, and south-eastern Lithuania, with such major cities as Lviv, Vilnius, and Grodno
no longer in Poland.

 In the Second Polish Republic the term "Kresy" roughly equated with the lands beyond the so-called Curzon Line, which was suggested after World War I in
December 1919 by the British Foreign Office as the eastern border of the re-emerging sovereign Republic following the century of partitions.
</item 13>

<item 14>
Soviet Unterzoegersdorf
Soviet Unterzoegersdorf (German: "Sowjet-Unterzögersdorf" ) is a fictitious country created by the art/technology/theory group monochrom.

 It is the "last existing appanage republic of the USSR", located inside the Republic of Austria.

 Unterzögersdorf is partially based on an existing village well-known to Johannes Grenzfurthner, the creator of the concept.

 As a kid and teenager, Grenzfurthner spent a lot of time at his grandparents' farm in the small village of Unterzögersdorf (a cadastral municipality of
Stockerau).

 His grandparents' stories about the Naziism, WWII and the Soviet occupation in allied-occupied Austria (1945-1955) form the inspirational basis of the
long-term project "Soviet Unterzoegersdorf".
</item 14>

<item 15>
Kolejka (game)
Kolejka ( ; Polish for "queue" or "line (of people)") is a board game designed by Karol Madaj and launched in February 2011 by Poland's Institute of National
Remembrance.

 It was designed to teach young generations about the hardships under communism (1945–1989), particularly the difficulty of acquiring consumer goods in the
shortage economy.

 The game has been described as inspired by "Monopoly".
</item 15>

<item 16>
FSC Star
Fabryka Samochodów Ciężarowych "Star" was a Polish truck manufacturer.

 The name comes from the City of Starachowice, where the factory is located.

 Their first vehicle was the "Star 20" in 1948.

 The most popular product was the "Star 266".

 The 266 model offered very good quality and powerful engines for a low price.

 It was sold in various countries for many years (not only in the Eastern Bloc; for example it was used by the Yemen Army).

 For many years FSC Star was a state-owned company.

 Star is now owned by MAN AG who eliminated the brand in January 2009.
</item 16>

<item 17>
Leader Trucks
Leader found their niche in the heavy transport market and built as a rigid 4x4 and 6x6 configuration for tray, tipper and agitator applications, they offered
reliable machines in the industries of earth-moving and off-road construction.

 Leader was notable for being the first manufacturer to fit Caterpillar engines to trucks, to fit automatic transmissions to diesel trucks in assembly, and the
first truck manufacturer in Australia to offer disc brakes.

 Leader boasted its components to be 80 percent Australian built with only the engine, transmission and steering box imported.

 By 1980, Leader had sold its 1000th truck in Australia and had also sold trucks to New Zealand, South Africa, Hong Kong, China and Indonesia.
</item 17>

<item 18>
Eastern Bloc
The Eastern Bloc was the group of socialist states of Central and Eastern Europe, generally the Soviet Union and the countries of the Warsaw Pact.

 The terms Communist Bloc and Soviet Bloc were also used to denote groupings of states aligned with the Soviet Union, although these terms might include states
outside Central and Eastern Europe.
</item 18>

<item 19>
Piątkowo transmitter
The Piątkowo transmitter (Polish designation: SLR Piątkowo) is a facility for directional radio and broadcasting of local FM and TV programmes at Piątkowo, a
northern residential district of the Polish city of Poznań.

 The Piątkowo transmitter, which is situated at and property of the Polish company Emitel, consists of two towers of different height and construction type.
</item 19>

<item 20>
J. A. Baczewski
J. A. Baczewski was a Polish company most well known for its fine spirits such as vodka and gin.

 The factory, dating back to the late 18th century, was based in Lwów (Lviv) and until 1939 was one of two most popular Polish export goods.
</item 20>
=== END ITEM id=ac71a58e59df81c5 ===

=== ITEM id=cc0129a773332831 ===
Gold sentences and facts:
Sentence 0: Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space as part of the Soviet Union's Interkosmos programme.
  Fact 0.0: Sigmund Werner Paul Jähn was born on 13 February 1937.
  Fact 0.1: Sigmund Werner Paul Jähn is a German cosmonaut.
  Fact 0.2: Sigmund Werner Paul Jähn is a pilot.
  Fact 0.3: In 1978 Sigmund Werner Paul Jähn became the first East German to fly in space.
  Fact 0.4: In 1978 Sigmund Werner Paul Jähn became the first German native to fly in space.
  Fact 0.5: The 1978 flight by Sigmund Werner Paul Jähn was part of the Soviet Union's Interkosmos programme.
Sentence 1: Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.
  Fact 1.0: Arne Christer Fuglesang was born on March 18, 1957.
  Fact 1.1: Arne Christer Fuglesang was born in Stockholm.
  Fact 1.2: Arne Christer Fuglesang is a Swedish physicist.
  Fact 1.3: Arne Christer Fuglesang is an ESA astronaut.
Sentence 2:  He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
  Fact 2.0: Arne Christer Fuglesang was first launched aboard the STS-116 Space Shuttle mission.
  Fact 2.1: That launch was on December 10, 2006, at 01:47 GMT.
  Fact 2.2: Arne Christer Fuglesang became the first Swedish citizen in space.

Retrieved items:
<item 1>
Bertalan Farkas
Bertalan Farkas (born August 2, 1949) is the first Hungarian cosmonaut and the first Esperantist in space.

 He is currently the president of Airlines Service and Trade.

 With Charles Simonyi's travel, Farkas is no longer the only Hungarian who has been to space (he is still the only astronaut, as Simonyi flew as a space
tourist).
</item 1>

<item 2>
Apollo 7
Apollo 7 was an October 1968 human spaceflight mission carried out by the United States.

 It was the first mission in the United States' Apollo program to carry a crew into space.

 It was also the first U.S. spaceflight to carry astronauts since the flight of Gemini XII in November 1966.

 The AS-204 mission, also known as "Apollo 1", was intended to be the first manned flight of the Apollo program.

 It was scheduled to launch in February 1967, but a fire in the cabin during a January 1967 test killed the crew.

 Manned flights were then suspended for 21 months, while the cause of the accident was investigated and improvements made to the spacecraft and safety
procedures, and unmanned test flights of the Saturn V rocket and Apollo Lunar Module were made.

 Apollo 7 fulfilled Apollo 1's mission of testing the Apollo Command/Service Module (CSM) in low Earth orbit.
</item 2>

<item 3>
Jean-François Clervoy
Jean-François André Clervoy (born 19 November 1958) is a French engineer and a CNES and ESA astronaut.

 He is a veteran of three NASA Space Shuttle missions.
</item 3>

<item 4>
Eberhard Köllner
Eberhard Köllner (born 29 September 1939 in Stassfurt, Germany) was selected for Soyuz 31 as the backup for Sigmund Jähn.
</item 4>

<item 5>
Christer Fuglesang
Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.

 He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
</item 5>

<item 6>
Patrick Baudry
Patrick Pierre Roger Baudry (born March 6, 1946 in Cameroon), is a retired Lieutenant Colonel in the French Air Force and a former CNES astronaut.

 In 1985, he became the second French citizen in space, after Jean-Loup Chrétien, when he flew aboard NASA's Space Shuttle mission STS-51-G.
</item 6>

<item 7>
Claude Nicollier
Claude Nicollier (born 2 September 1944 in Vevey, Switzerland) is the first astronaut from Switzerland.

 He has flown on four Space Shuttle missions.

 His first spaceflight (STS-46) was in 1992, and his final spaceflight (STS-103) was in 1999.

 He took part in two servicing missions to the Hubble Space Telescope (called STS-61 and STS-103).

 During his final spaceflight he participated in a spacewalk, becoming the first European Space Agency astronaut to do so during a Space Shuttle mission
(previous ESA astronauts conducted spacewalks aboard "Mir", see List of spacewalks and moonwalks 1965–1999).

 In 2000 he was assigned to the Astronaut Office Extravehicular Activity Branch, while maintaining a position as Lead ESA Astronaut in Houston.

 Nicollier retired from ESA in April 2007.
</item 7>

<item 8>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 8>

<item 9>
Samantha Cristoforetti
Samantha Cristoforetti (] ; born 26 April 1977 in Milan) is an Italian European Space Agency astronaut, Italian Air Force pilot and engineer.

 She holds the record for the longest uninterrupted spaceflight of a European astronaut (199 days, 16 hours), and until June 2017 held the record for the
longest single space flight by a woman until this was broken by Peggy Whitson.

 She is also the first Italian woman in space.

 Samantha Cristoforetti is also known as the first person who brewed an espresso coffee in space.
</item 9>

<item 10>
Magnus von Braun
Magnus "Mac" Freiherr von Braun (10 May 1919 – 21 June 2003) was a German chemical engineer, Luftwaffe aviator, and rocket scientist at Peenemünde, the
Mittelwerk, and after emigrating to the United States via Operation Paperclip, at Fort Bliss.

 He was the brother of Sigismund and Wernher von Braun.
</item 10>

<item 11>
Hans Schlegel
Hans Wilhelm Schlegel (Überlingen, 3 August 1951) is a German physicist, an ESA astronaut, and a veteran of two NASA Space Shuttle missions.
</item 11>

<item 12>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 12>

<item 13>
Jean-Loup Chrétien
Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force),
and a former CNES spationaut.

 He flew on two Franco-Soviet space missions and a NASA Space Shuttle mission.

 Chrétien was the first Frenchman and the first western European in space.
</item 13>

<item 14>
Man Will Conquer Space Soon!
Man Will Conquer Space Soon!

 was the title of a famous series of 1950s magazine articles in "Collier's" detailing Wernher von Braun's plans for manned spaceflight.

 Edited by Cornelius Ryan, the individual articles were authored by such space notables of the time as Willy Ley, Fred Lawrence Whipple, Dr. Joseph Kaplan, Dr.
Heinz Haber, and von Braun.

 The articles were illustrated with paintings and drawings by Chesley Bonestell, Fred Freeman, and Rolf Klep, some of the finest magazine illustrators of the
time.
</item 14>

<item 15>
Michael P. Anderson
Michael Phillip Anderson (December 25, 1959 – February 1, 2003) was a United States Air Force officer and NASA astronaut.

 Anderson and his six fellow crew members were killed in the Space Shuttle "Columbia" disaster when the craft disintegrated during its re-entry into the Earth's
atmosphere.

 Anderson served as the payload commander and lieutenant colonel in charge of science experiments on the Columbia.

 Anderson is a recipient of the Congressional Space Medal of Honor.
</item 15>

<item 16>
Jenny Nyström
Jenny Eugenia Nyström (13 or 15 June 1854 in Kalmar, Sweden – 17 January 1946 in Stockholm) was a painter and illustrator who is mainly known as the person who
created the Swedish image of the "jultomte" on numerous Christmas cards and magazine covers, thus linking the Swedish version of Santa Claus to the gnomes of
Scandinavian folklore.
</item 16>

<item 17>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 17>

<item 18>
Sigmund Jähn
Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space
as part of the Soviet Union's Interkosmos programme.
</item 18>

<item 19>
Soyuz T-6
Soyuz T-6 was a manned spaceflight to Earth orbit to the Salyut 7 space station in 1982.

 Along with two Soviet cosmonauts, the crew included a Frenchman, Jean-Loup Chrétien.
</item 19>

<item 20>
Ernst Messerschmid
Prof. Dr. Ernst Willi Messerschmid (born May 21, 1945) is a German physicist and former astronaut.
</item 20>
=== END ITEM id=cc0129a773332831 ===
