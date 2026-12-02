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

=== ITEM id=4f4b419eaa2a6992 ===
Gold sentences and facts:
Sentence 0: Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ; sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
  Fact 0.0: Lynne is the eldest of the Slater sisters.
  Fact 0.1: Lynne arrives in Albert Square in 2000.
  Fact 0.2: Lynne arrives in Albert Square with her family.
  Fact 0.3: Lynne's father is Charlie, played by Derek Martin.
  Fact 0.4: Lynne's sister Kat is played by Jessie Wallace.
  Fact 0.5: Lynne's sister Little Mo is played by Kacey Ainsworth.
  Fact 0.6: Lynne's sister Zoe is played by Michelle Ryan.
  Fact 0.7: Lynne's grandmother is Mo, played by Laila Morse.
  Fact 0.8: Unlike Little Mo and Zoe, Lynne is aware that Zoe is in fact Kat's daughter.
  Fact 0.9: Lynne helps keep the family secret that Zoe is Kat's daughter until Kat reveals the truth to Zoe.

Retrieved items:
<item 1>
Lynne Hobbs
Lynne is a fierce judge of right and wrong , although she is not always able to practise what she preaches . She has a turbulent relationship with husband Garry
( Ricky Groves ) , but despite her complaints about him , it ends up being Lynne 's adultery that puts their relationship in jeopardy long before Garry strays .
Contents ( hide ) 1 Storylines 1.1 Backstory 1.2 2000 -- 2004 2 Creation and development 3 In popular culture 4 References 5 External links Storylines ( edit )
Backstory ( edit ) Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ;
sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne
is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
</item 1>

<item 2>
Slasher (TV series)
Cast and characters ( edit ) Recurring cast members ( edit ) Actor Character per season The Executioner Guilty Party Katie McGrath Sarah Bennett Does not appear
Brandon Jay McLaren Dylan Bennett Does not appear Steve Byers Cam Henry Does not appear Patrick Garrow Tom Winston Does not appear Dean McDermott Iain Vaughn
Alan Haight Christopher Jacot Robin Turner Antoine Wendy Crewson Brenda Merrit Does not appear Leslie Hope Does not appear Judith Berry Lovell Adams - Gray Does
not appear Peter Broome Paula Brancati Jana Singer Dawn Duguin Jim Watson Young Alan Henry Noah Jenkins Paulino Nunes Does not appear Mark Rankin Ty Olsson Does
not appear Benny Ironside Joanne Vannicola Debbie Renée Sebastian Pigott Does not appear Owen `` Wren '' Turnbull Madison Cheeatow Does not appear Keira Melinda
Shankar Does not appear Talvinder Gill Kaitlyn Leeb Does not appear Susan Lam Rebecca Liddiard Does not appear Andi Criss Jefferson Brown Trent McBride Gene
Season 1 : the Executioner ( edit ) Main ( edit ) Katie McGrath as Sarah Bennett . An artist , Sarah returns with her husband to Waterbury , where she becomes
proprietor of her own art gallery .
</item 2>

<item 3>
Lynne Hobbs
links ( edit ) Lynne Hobbs at BBC Online EastEnders characters Present and future characters Kathy Beale Sharon Watts Ian Beale Dot Cotton Martin Fowler Phil
Mitchell Sonia Fowler Robbie Jackson Mel Owen Billy Mitchell Mo Harris Kat Slater Patrick Trueman Louise Mitchell Bobby Beale Stacey Slater Jean Slater Honey
Mitchell Denise Fox Max Branning Janet Mitchell Shirley Carter Jay Brown Rainie Cross Masood Ahmed Jack Branning Whitney Dean Tiffany Butcher Kim Fox Cora Cross
Tina Carter Linda Carter Mick Carter Charlie Cotton ( hide ) Past characters AJ Ahmed Della Alexander Johnny Allen Ruby Allen Aunt Sal Tom Banks Geoff Barnes
Clare Bates Debbie Bates Laurie Bates Nigel Bates Cindy Beale Jane Beale Laura Beale Lou Beale Lucy Beale Pete Beale Peter Beale Steven Beale Polly Becker Adam
Best Manda Best Abi Branning Alice Branning April Branning Bradley Branning Derek Branning Jim Branning Lauren Branning Suzy Branning Tanya Branning Aidan
Brosnan Diane Butcher Frank Butcher Janine Butcher Liam Butcher Mo Butcher Pat Butcher Ricky Butcher Kelvin Carpenter Tony Carpenter Nancy Carter Stan Carter
Zsa Zsa Carter Lorna Cartwright Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986
</item 3>

<item 4>
Lynne Hobbs
In January 2016 , Lynne attends Charlie 's funeral off - screen . Creation and development ( edit ) In 2000 , EastEnders ' executive producer John Yorke decided
to introduce the `` classic '' Slater family . He felt the show needed to go back to its roots and bring back some traditional values . BBC 's head of drama ,
Mal Young commented , `` We do not have enough solid families in the soap , there were a lot of fractured families and people who were alone . '' The family
were created as a replacement for the di Marco family , who were axed by Yorke . The family consisted of , grandmother Mo Harris ( Laila Morse ) , father
Charlie ( Derek Martin ) , his four children , Lynne ( Elaine Lordan ) , Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) , Zoe ( Michelle Ryan ) , as
well as Lynne 's boyfriend Garry Hobbs ( Ricky Groves ) . It later transpired that Kat was the mother of Zoe , after being raped by her uncle Harry Slater (
Michael Elphick ) .
</item 4>

<item 5>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 5>

<item 6>
Lynne Hobbs
Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie McFarlane Poppy Meadow Darren Miller Demi Miller Keith Miller Mickey Miller Rosie Miller Rob Minter
Archie Mitchell Ben Mitchell Danny Mitchell Glenda Mitchell Grant Mitchell Jamie Mitchell Kate Mitchell Little Mo Mitchell Peggy Mitchell Ronnie Mitchell Roxy
Mitchell Sam Mitchell Tiffany Mitchell Vinnie Monks Alfie Moon Anthony Moon Danny Moon Eddie Moon Jake Moon Michael Moon Nana Moon Spencer Moon Tyler Moon
Trevor Morgan Rod Norman Andy O'Brien Mercy Olubunmi Ali Osman Mehmet Osman Sue Osman Steve Owen Annie Palmer George Palmer Lola Pearce Minty Peterson Frankie
Pierre Paul Priestly Irene Raymond Louise Raymond Simon Raymond Terry Raymond Dennis Rickman Binnie Roberts Roly Willy Roper Matthew Rose Colin Russell Mandy
Salter Trevor Short Lydia Simmonds Ethel Skinner Charlie Slater Sean Slater Zoe Slater Leon Small Babe Smith Gus Smith Mary Smith Dan Sullivan Gavin Sullivan
Dawn Swann Celestine and Etta Tavernier Clyde Tavernier Hattie Tavernier Jules Tavernier Kelly Taylor Heather Trott Anthony Trueman Paul Trueman Yolande Trueman
Owen Turner Angie Watts Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe
</item 6>

<item 7>
Dancing on Ice
Cousins was absent for weeks 6 and 7 due to commentating the 2014 Winter Olympics , so former judge Nicky Slater returned in his place and Barber was temporary
head judge . Celebrity Original series Professional partner Status Jorgie Porter Series 7 -- 2nd Sylvain Longchambon Eliminated 1st Joe Pasquale Series 8 -- 7th
Robin Johnstone Eliminated 2nd David Seaman Series 1 -- 4th Frankie Poultney Eliminated 3rd Gary Lucy Series 5 -- 2nd Katie Stainsby Eliminated 4th Todd Carty
Series 4 -- 9th Alexandra Schauman Eliminated 5th Zaraah Abrahams Series 3 -- 3rd Andrew Buchanan Eliminated 6th Bonnie Langford Series 1 -- 3rd Andrei Lipanov
Eliminated 7th Gareth Gates Series 3 -- 4th Brianne Delcourt Eliminated 8th Suzanne Shaw Series 3 -- 1st Matt Evers Eliminated 9th Kyran Bracken Series 2 -- 1st
Nina Ulanova Eliminated 10th Sam Attwater Series 6 -- 1st
</item 7>

<item 8>
Lynne Hobbs
Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe Wicks Kevin Wicks Lorraine Wicks Simon Wicks Debbie Wilkins Cindy Williams
James Willmott - Brown Willy May Wright Lists of characters By year : 1985 1986 2017 2018 Others : Flaherty family Dickens Hill inmates The Banned band members
Characters from spin - offs Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lynne_Hobbs&oldid=838104750 '' Categories : EastEnders characters
Fictional characters introduced in 2000 Female characters in television Hidden categories : Articles needing additional references from March 2011 All articles
needing additional references All articles with unsourced statements Articles with unsourced statements from January 2011 Use dmy dates from March 2011 Talk
Contents About Wikipedia Gaeilge Edit links This page was last edited on 24 April 2018 , at 23 : 33 . About Wikipedia
</item 8>

<item 9>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 9>

<item 10>
Lynne Hobbs
Unsourced material may be challenged and removed . ( March 2011 ) ( Learn how and when to remove this template message ) Lynne Hobbs EastEnders character
Portrayed by Elaine Lordan Duration 2000 -- 2004 First appearance Episode 2003 18 September 2000 ( 2000 - 09 - 18 ) Last appearance Episode 2756 2 July 2004 (
2004 - 07 - 02 ) Created by Tony Jordan Introduced by John Yorke Spin - off appearances Slaters in Detention ( 2003 ) Classification Former ; regular Profile
Other names Lynne Slater Occupation Café worker ( show ) Family Father Charlie Slater Mother Viv Slater Sisters Kat Slater Little Mo Mitchell Belinda Peacock
Husband Garry Hobbs ( 2001 -- 2004 ) Daughters Vivienne Hobbs Grandmothers Mo Harris Uncles Harry Slater Nephews Freddie Mitchell Nieces Zoe Slater Lynne Hobbs
( also Slater ) is a fictional character from the BBC soap opera EastEnders , played by Elaine Lordan from September 2000 to July 2004 .
</item 10>
=== END ITEM id=4f4b419eaa2a6992 ===

=== ITEM id=66fca7cda3574fc8 ===
Gold sentences and facts:
Sentence 0: The Compromise of 1877 was an informal , unwritten deal that settled the intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina , Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient .
  Fact 0.0: The Compromise of 1877 was an informal, unwritten deal.
  Fact 0.1: The Compromise of 1877 settled the intensely disputed 1876 U.S. presidential election.
  Fact 0.2: The Compromise resulted in the United States federal government pulling the last troops out of the South.
  Fact 0.3: The Compromise formally ended the Reconstruction Era.
  Fact 0.4: Through the Compromise, Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden.
  Fact 0.5: The White House was awarded to Hayes on the understanding that Hayes would remove the federal troops.
  Fact 0.6: The federal troops' support was essential for the survival of Republican state governments in South Carolina, Florida and Louisiana.
  Fact 0.7: The compromise involved Democrats who controlled the House of Representatives.
  Fact 0.8: The compromise involved the Democrats allowing the decision of the Electoral Commission to take effect.
  Fact 0.9: The outgoing president, Republican Ulysses S. Grant, removed the soldiers from Florida.
  Fact 0.10: As president, Rutherford B. Hayes removed the remaining troops from South Carolina.
  Fact 0.11: As president, Rutherford B. Hayes removed the remaining troops from Louisiana.
  Fact 0.12: When the troops left, many white Republicans also left.
  Fact 0.13: When the troops left, the 'Redeemer' Democrats took control.
  Fact 0.14: The 'Redeemer' Democrats already dominated other state governments in the South.
  Fact 0.15: What was exactly agreed in the Compromise of 1877 is somewhat contested.
  Fact 0.16: The documentation of the Compromise of 1877 is insufficient.

Retrieved items:
<item 1>
Compromise of 1877
References ( edit ) Jump up ^ Michael Les Benedict , `` Southern Democrats in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal
of Southern History ( 1980 ) : 489 - 524 . in JSTOR Jump up ^ Jones , Stephen A. ; Freedman , Eric ( 2011 ) . Presidents and Black America . CQ Press . p. 218 .
ISBN 9781608710089 . In an eleventh - hour compromise between party leaders - considered the `` Great Betrayal '' by many blacks and southern Republicans ...
Jump up ^ Woodward , C. Vann ( 1966 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Boston : Little , Brown and Company . pp.
169 -- 171 . Jump up ^ Donald Richard Deskins ; Hanes Walton ; Sherman C. Puckett ( 2010 ) . Presidential Elections , 1789 - 2008 : County , State , and
National Mapping of Election Data . U of Michigan Press . p. 211 .
</item 1>

<item 2>
Compromise of 1877
The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina
and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other
state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient . Black Republicans felt betrayed as they
lost power and were subject to discrimination and harassment to suppress their voting . by 1905 most black men were effectively disenfranchised by state
legislatures in every southern state . Contents ( hide ) 1 Terms of compromise 2 Results 3 Interpretations 4 References 5 Further reading 6 External links Terms
of compromise ( edit ) The compromise essentially stated that Southern Democrats would acknowledge Hayes as president , but only on the understanding that
Republicans would meet certain demands . The following elements are generally said to be the points of the compromise : The removal of all U.S. military forces
from the former Confederate states . At the time , U.S.
</item 2>

<item 3>
Compromise of 1877
They met secretly at Wormley 's Hotel in Washington to forge a compromise with aid to internal improvements : bridges , canals and railroads wanted by the South
. But Peskin notes that no serious federal effort was made after Hayes took office to fund a railroad or provide other federal aid for improvements . An
opposing interest group representing the Southern Pacific actually thwarted Scott 's proposed Texas and Pacific scheme , and ultimately ran its own line to New
Orleans . Some historians , such as Allan Peskin , argue that the assurances offered to some Southern Democrats to prevent a filibuster were not a compromise
but a foregone conclusion , as Tilden did not command sufficient support . Peskin admits that Woodward 's interpretation had become almost universally accepted
in the nearly quarter century since he had published it . As not all terms of the agreement were met , Peskin believes there was really no deal between the
North and South in 1877 . He also suggests that Northern Democrats were more significant in quashing the filibuster than those from the South . For instance ,
Samuel J. Randall ( D - Pennsylvania ) was Speaker of the House and prevented the filibuster .
</item 3>

<item 4>
Connecticut Compromise
The small States became increasingly discontented , and some threatened to withdraw . On July 2 , the Convention was deadlocked over giving each State an equal
vote in the upper house , with five States in the affirmative , five in the negative , and one divided . The problem was referred to a committee consisting of
one delegate from each State to reach a compromise . On July 5 , the committee submitted its report , which became the basis for the `` Great Compromise '' of
the Convention . The report recommended that in the upper house each State should have an equal vote and in the lower house , each State should have one
representative for every 40,000 inhabitants , counting slaves as three - fifths of an inhabitant , and that money bills should originate in the lower house (
not subject to amendment by the upper chamber ) . After six weeks of turmoil , North Carolina switched its vote to equal representation per state and
Massachusetts abstained , and a compromise was reached , being called the `` Great Compromise . ''
</item 4>

<item 5>
Compromise of 1877
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 5>

<item 6>
Compromise of 1877
He tightened military security , and nobody marched on Washington . Hayes was peacefully inaugurated . Points 1 and 2 of the compromise took effect . Hayes had
already announced his support for the restoration of `` home rule , '' which would involve federal troop removal , before the election . It was not unusual ,
nor unexpected , for a president , especially one so narrowly elected , to select a cabinet member favored by the other party . Points 3 and 4 were never
enacted ; it is possible there was no firm agreement about them . Whether by informal deal or simply reassurances already in line with Hayes 's announced plans
, talks with Southern Democrats satisfied the worries of many . This prevented a Congressional filibuster that had threatened to extend resolution of the
election dispute beyond Inauguration Day 1877 . Interpretations ( edit ) C. Vann Woodward ( 1951 ) argued for an economic interpretation , saying that emerging
business and industry interests of the New South found common ground with Republican businessmen , particularly with the railroads .
</item 6>

<item 7>
Compromise of 1877
( Oxford University Press , 1982 ) pp. 417 -- 50 . Downs , Gregory P. ( 2012 ) . `` The Mexicanization of American Politics : The United States ' Transnational
Path from Civil War to Stabilization '' . The American Historical Review . 117 ( 2 ) : 387 -- 409 . doi : 10.1086 / ahr. 117.2. 387 . Frantz , Edward O . The
Door of Hope : Republican Presidents and the First Southern Strategy , 1877 -- 1933 ( University Press of Florida . 2011 ) Peskin , Allan ( 1973 ) . `` Was
There a Compromise of 1877 '' . The Journal of American History . 60 ( 1 ) : 63 -- 75 . doi : 10.2307 / 2936329 . ISSN 1936 - 0967 . JSTOR 2936329 -- via JSTOR
. ( Registration required ( help ) ) . Polakoff , Keith Ian .
</item 7>

<item 8>
Compromise of 1877
Democratic groups worked to suppress black voting by intimidation and fraud but , after regaining power again at the turn of the 20th century , passed
constitutions and laws to disenfranchise blacks ( as well as many poor whites ) in states such as Alabama and others . As there was no change in congressional
apportionment , southern whites accrued great power by controlling all the seats of the region based on states ' total populations . In The Mexicanization of
American Politics : The United States ' Transnational Path from Civil War to Stabilization ( 2012 ) , Downs rejects the idea that this was an era of easy
reconciliation and political stability . Instead he shows many Americans feared `` Mexicanization '' of politics , whereby force would be used to settle a
presidential election , as force had been used to settle certain state elections in the South . Downs explores how Mexicanization was roundly rejected and
stability was achieved .
</item 8>

<item 9>
Compromise of 1877
, Region , Race , and Reconstruction : Essays in Honor of C. Van Woodward ( New York , 1982 ) , 417 - 50 Jump up ^ Michael Les Benedict , `` Southern Democrats
in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal of Southern History ( 1980 ) : 489 - 524 . Further reading ( edit )
Benedict , Michael Les . `` Southern Democrats in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal of Southern History ( 1980
) : 489 - 524 . in JSTOR Clendenen , Clarence C. ( October 1969 ) . `` President Hayes ' `` Withdrawal '' of the Troops : An Enduring Myth `` . The South
Carolina Historical Magazine . 70 ( 4 ) : 240 -- 250 . DeSantis , Vincent P. `` Rutherford B. Hayes and the Removal of the Troops and the End of Reconstruction
'' in Region , Race and Reconstruction edited by Morgan Kousser and James McPherson .
</item 9>

<item 10>
Compromise of 1877
He was more interested in ensuring that the Radical state government in Louisiana was abandoned than in any southern railroad . Vincent DeSantis argues that the
Republican Party abandoned Southern blacks to the rule of the racist Democratic Party in order to gain the support of Democrats for Hayes ' presidency . In any
case , Reconstruction ended . The dominance of the Democratic Party in the South was cemented with the ascent of the `` Redeemer '' governments that displaced
the Republican governments . After 1877 , support for white supremacy generally caused whites to vote for Democrats and the region became known as the `` Solid
South . '' Until the end of the 19th century , black Republicans continued to elect numerous candidates to local office , although Democrats controlled most
state representative and statewide seats , except for a brief period of fusion governments supported by Republicans and Populists . The majority of white voters
supported national Democratic candidates well into the 20th century before shifting to the Republican Party . This later shift to the Republican party followed
the 1964 Civil Rights Act , which was introduced by Democratic President Lyndon B. Johnson and supported by most Republicans and northern Democrats .
</item 10>

<item 11>
Compromise of 1877
Compromise of 1877 - wikipedia Compromise of 1877 Jump to : navigation , search A political cartoon by Joseph Keppler depicts Roscoe Conkling as a character
Mephistopheles ( the Devil ) while Rutherford B. Hayes strolls off with the prize of the `` Solid South '' depicted as a woman . The caption quotes Goethe : ``
Unto that Power he doth belong Which only doeth Right while ever willing Wrong . '' The Compromise of 1877 was an informal , unwritten deal that settled the
intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally
ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the
understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina ,
Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take
effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida .
</item 11>

<item 12>
Compromise of 1877
U of Michigan Press . p. 211 . Jump up ^ C. Vann Woodward ( 1991 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Oxford UP .
pp. 200 -- 2 ` . Jump up ^ Downs , 2012 Jump up ^ C. Vann Woodward ( 1991 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction .
Oxford UP . pp. 200 -- 2 ` . ^ Jump up to : Allan Peskin , `` Was There a Compromise of 1877 ? '' , The Journal of American History Vol. 60 , No. 1 ( Jun. ,
1973 ) , pp. 63 - 75 , via JSTOR Jump up ^ Vincent P. DeSantis , `` Rutherford B. Hayes and the Removal of the Troops and the End of Reconstruction , '' in J.
Morgan Kousser and James M. McPherson , eds.
</item 12>

<item 13>
Connecticut Compromise
It was not until July 23 that representation was finally settled . What was ultimately included in the constitution was a modified form of this plan , partly
because the larger states disliked it . In committee , Benjamin Franklin modified Sherman 's proposal to make it more acceptable to the larger states . He added
the requirement that revenue bills originate in the house . The final vote on the Connecticut Compromise on July 16 left the Senate looking to the Confederation
Congress . In the preceding weeks of debate , James Madison of Virginia , Rufus King of New York , and Gouverneur Morris of Pennsylvania each vigorously opposed
the compromise for this reason . For the nationalists , the Convention 's vote for the compromise was a stunning defeat . However , on July 23 , they found a
way to salvage their vision of an elite , independent Senate . Just before most of the convention 's work was referred to the Committee of Detail , Gouverneur
Morris and Rufus King moved that state 's members in the Senate be given individual votes , rather than voting en bloc , as they had in the Confederation
Congress .
</item 13>

<item 14>
Compromise of 1877
military forces from the former Confederate states . At the time , U.S. troops remained in only Louisiana , South Carolina , and Florida , but the Compromise
completed their withdrawal from the region . The appointment of at least one Southern Democrat to Hayes ' cabinet . ( David M. Key of Tennessee was appointed as
Postmaster General . ) The construction of another transcontinental railroad using the Texas and Pacific in the South ( this had been part of the `` Scott Plan
, '' proposed by Thomas A. Scott of the Pennsylvania Railroad ; he had initiated negotiations resulting in the final compromise ) . Legislation to help
industrialize the South and restore its economy following Reconstruction and the Civil War . The right to deal with blacks without northern interference . In
exchange , Democrats would accept the Republican Hayes as president by not employing the filibuster during the joint session of Congress needed to confirm the
election . Results ( edit ) After the Compromise , a few Democrats complained loudly that Tilden had been cheated . There was talk of forming armed units that
would march on Washington , but President Grant was ready for that . He tightened military security , and nobody marched on Washington . Hayes was peacefully
inaugurated .
</item 14>

<item 15>
Compromise of 1877
( Registration required ( help ) ) . Polakoff , Keith Ian . The Politics of Inertia : The Election of 1876 and the End of Reconstruction ( 1973 ) Riddleberger ,
Patrick W. ( 1960 ) . `` The Radicals ' Abandonment of the Negro During Reconstruction '' . The Journal of Negro History . 45 ( 2 ) : 88 -- 102 . doi : 10.2307
/ 2716572 . JSTOR 2716572 -- via JSTOR . Simpson , Brooks D. `` Ulysses S. Grant and the Electoral Crisis of 1876 - 1877 , '' Hayes Historical Journal ( 1992 )
11 # 2 pp 5 -- 22 . Woodward , C. Vann ( 1951 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Oxford University Press .
External links ( edit ) Samueltilden.com : History of Samuel J. Tilden website Rbhayes.org : R.B.
</item 15>

<item 16>
Compromise of 1877
Downs explores how Mexicanization was roundly rejected and stability was achieved . Whatever deals may or may not have taken place on the side , in formal legal
terms , the election of 1876 was not decided by such acts , but by the official vote of Congress to accept the recommendations of the Electoral Commission they
themselves had set up as a way out of the election impasse . The expectation in setting up the committee had been that its decisions would be accepted by
Congress . It was only when certain Democrats disagreed with the commission 's decisions in favor of Hayes that this arrangement was jeopardized . This
Democratic group threatened a filibuster ( opposed by Republicans and Congressional Democratic leadership as well ) that would prevent the agreed - upon vote
from taking place . Discussions of the points in the alleged compromise were related to persuading key Democrats against accepting a filibuster . The very
threat of a filibuster -- a measure used by a minority to prevent a vote -- indicates that there were already sufficient votes for accepting the commission 's
recommendations .
</item 16>

<item 17>
Connecticut Compromise
Connecticut Compromise - wikipedia Connecticut Compromise Jump to : navigation , search This article is about the agreement sometimes referred to as the Great
Compromise . For the song by John Prine , see The Great Compromise ( song ) . The Connecticut Compromise ( also known as the Great Compromise of 1787 or Sherman
Compromise ) was an agreement that large and small states reached during the Constitutional Convention of 1787 that in part defined the legislative structure
and representation that each state would have under the United States Constitution . It retained the bicameral legislature as proposed by Roger Sherman , along
with proportional representation of the states in the lower house , but required the upper house to be weighted equally between the states . Each state would
have two representatives in the upper house . Contents ( hide ) 1 Context 2 The Compromise 3 Aftermath 4 See also 5 References Context ( edit ) On May 29 , 1787
, Edmund Randolph of the Virginia delegation proposed the creation of a bicameral legislature . Under his proposal , membership in both houses would be
allocated to each state proportional to its population ; however , candidates for the lower house would be nominated and elected by the people of each state .
</item 17>

<item 18>
The Compromise of 1877 informally resolved the disputed 1876 election: Democrats accepted Republican Rutherford B. Hayes’s victory and avoided a filibuster,
while federal troops withdrew from Louisiana and South Carolina (Grant had already removed them from Florida). Reconstruction ended, enabling white “Redeemer”
Democrats to regain Southern control. Proposed concessions—including railroad aid and industrial investment—were not enacted, and historians dispute whether a
formal bargain existed. Black Americans faced renewed repression and, over time, widespread
</item 18>

<item 19>
Compromise of 1877
Hayes Presidential Library Southernspaces.org : `` Corporations , Corruption , and the Modern Lobby : A Gilded Age Story of the West and the South in Washington
, D.C. '' -- by Richard White in Southern Spaces ( 16 April 2009 ) . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Compromise_of_1877&oldid=835984417 '' Categories : Reconstruction Era African - American history History of the
Southern United States 1877 in the United States Rutherford B. Hayes Hidden categories : All articles with unsourced statements Articles with unsourced
statements from November 2016 Articles with unsourced statements from August 2017 Pages with login required references or sources Talk Contents About Wikipedia
Español Français 한국어 Lietuvių 日本 語 Português Русский Simple English Svenska Edit links This page was last edited on 11 April 2018 , at 23 : 51 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 19>

<item 20>
Connecticut Compromise
Then Oliver Ellsworth , a leading proponent of the Connecticut Compromise , supported their motion , and the Convention adopted the Compromise . Since the
Convention had early acquiesced in the Virginia Plan 's proposal that senators have long terms , restoring that Plan 's vision of individually powerful senators
stopped the Senate from becoming a strong safeguard of federalism . State governments lost their direct say in Congress 's decisions to make national laws . As
the personally influential senators received terms much longer than the state legislators who elected them , they became substantially independent . The
compromise continued to serve the self - interests of small - state political leaders , who were assured of access to more seats in the Senate than they might
otherwise have obtained . Aftermath ( edit ) Senate representation was explicitly protected in Article Five of the United States Constitution : ... no state ,
without its consent , shall be deprived of its equal suffrage in the Senate . This agreement allowed deliberations to continue and thus led to the Three -
Fifths Compromise , which further complicated the issue of popular representation in the House .
</item 20>
=== END ITEM id=66fca7cda3574fc8 ===

=== ITEM id=ba4818ee2a08a79d ===
Gold sentences and facts:
Sentence 0: In 1980 , The Shining became the basis for a film adaptation directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel . The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 .
  Fact 0.0: The Shining became the basis for a film adaptation in 1980.
  Fact 0.1: The Shining film adaptation was directed by Stanley Kubrick.
  Fact 0.2: Kubrick's vision for the movie differed from Stephen King's significantly in many ways.
  Fact 0.3: Kubrick's vision differed from King's in the portrayal of the Overlook Hotel.
  Fact 0.4: The exteriors of Kubrick's Overlook were supplied by the Timberline Lodge.
  Fact 0.5: The Timberline Lodge is on the slopes of Mt. Hood in Oregon.
  Fact 0.6: Inspiration for the interior sets of the Kubrick film came from the 1927 Ahwahnee Hotel in Yosemite National Park.
  Fact 0.7: The interior sets were erected at Elstree Studios in England.
  Fact 0.8: The management of the Timberline Lodge was fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie.
  Fact 0.9: The management of the Timberline Lodge insisted that Kubrick change the haunted room in the film to Room 237.

Retrieved items:
<item 1>
The Stanley Hotel
The Stanley Hotel U.S. National Register of Historic Places U.S. Historic district Location 333 Wonderview Avenue , Estes Park , Colorado Coordinates 40 ° 23 ′
0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N 105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Coordinates : 40 ° 23 ′ 0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N
105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Architect Freelan Oscar Stanley , T. Robert Weiger , Henry Rogers Architectural style Colonial Revival NRHP reference #
85001256 Added to NRHP May 26 , 1977 ( Expanded June 20 , 1985 & April 16 , 1998 ) The Stanley Hotel is a 142 - room Colonial Revival hotel in Estes Park ,
Colorado .
</item 1>

<item 2>
The Stanley Hotel
Room 217 remains the hotel 's most requested accommodation . Film location and arts venue ( edit ) In 1980 , The Shining became the basis for a film adaptation
directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel .
The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at
Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would
refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 . In 1997 The
Shining TV series was produced , with the Stanley Hotel as the primary shooting location . A playhouse version of the main building which adorned the lawn of
the Overlook Hotel in the series can be viewed in the basement of the Stanley .
</item 2>

<item 3>
The Stanley Hotel
The Hotel has also been used as a filming location for other movies and TV shows ; most notably , as the fictional `` Hotel Danbury '' of Aspen , CO , in the
1994 film Dumb and Dumber . From 2013 to 2015 , the hotel property hosted the Stanley Film Festival , an independent horror film festival operated by the Denver
Film Society , held in early May . The festival featured screenings , panels , student competitions , audience awards and receptions . The Stanley Film Festival
was put on hiatus in 2016 , and canceled for 2017 . The historic Stanley Concert Hall serves as venue for various musical groups such as country - punk band
Murder By Death which has performed a Shining - themed series of concerts in the space . Haunted reputation ( edit ) Despite a peaceful early history , in the
years following the publication of The Shining , The Stanley Hotel has gained a reputation among paranormal investigators for frequent activity . The hotel
offers guided `` Ghost Tours '' to guests and visitors which feature spaces reputed to be exceptionally active . The hotel has also served as a location for
numerous paranormal investigation shows such as Ghost Hunters and Ghost Adventures .
</item 3>

<item 4>
The Stanley Hotel
The hedge maze ( edit ) In 2015 , the open area in front of the hotel , originally a driveway for Stanley Steamers and a promenade for guests to enjoy mountain
views , was replaced with a hedge maze . This non-historic feature was added to evoke the hotel 's connection to The Shining . Although a hedge maze features
prominently in Stanley Kubrick 's version of The Shining , no such feature can be found in Stephen King 's novel . The lawn of the Overlook Hotel , as King
imagined it , was adorned with topiary animals and it was set that way for the shooting of the miniseries in 1996 . Historically , neither feature existed at
the Stanley . The design was the result of a competition , chosen from amongst 300 entrants from across the globe . The winning submission was designed by New
York architect Mairim Dallaryan Standing . In 2016 , John Cullen , owner of the Stanley Hotel , announced a competition for a sculpture to be the centerpiece of
the terrace in front of the hotel . Sculptors Sutton Betti and Daniel Glanz won the competition with a sculpture of F.O.
</item 4>

<item 5>
The Stanley Hotel
Contents ( hide ) 1 History 2 Gallery 3 Architecture 3.1 Main Building 3.2 Concert Hall 3.3 The Lodge 3.4 The Hedge Maze 4 The Shining 5 Film location and arts
venue 6 Haunted reputation 7 Famous Guests 8 Ownership History 9 See also 10 References 11 External links History ( edit ) In 1903 , the Yankee steam - powered
car inventor Freelan Oscar Stanley ( 1849 - 1940 ) was stricken with a life - threatening resurgence of tuberculosis . The most highly recommended treatment of
the day was fresh , dry air with lots of sunlight and a hearty diet . Therefore , like many `` lungers '' of his day , Stanley resolved to take the curative air
of Rocky Mountain Colorado . He and Flora arrived in Denver in March and , in June , decided to spend the rest of the summer in the mountains , in Estes Park .
Over the course of the season , Stanley 's health improved dramatically . Impressed by the beauty of the valley and grateful for his recovery , he decided to
return every year .
</item 5>

<item 6>
The Stanley Hotel
The stage features a trap door , used for theatrical entrances and exits . The lower level once housed a bowling alley . This feature has long since disappeared
but it possibly resembled the one at the Stanley 's Hunnewell Club in Newton , pictures of which are archived in the Newton Free Library . The hall underwent
extensive repair and renovation in the 2000s . The Lodge ( edit ) Once called Stanley Manor , this smaller hotel between the main structure and the concert hall
is a 2 : 3 scaled - down version of the main hotel . Unlike its model , the manor was fully heated from completion in 1910 which may indicate that Stanley
planned to use it as a winter resort when the main building was closed for the season . However , unlike many other Colorado mountain towns now famous for their
winter sports , Estes Park never attracted off - season visitors in Stanley 's day and the manor remained empty for much of the year . Today it is called The
Lodge and serves as a bed - and - breakfast off - limits to the public .
</item 6>

<item 7>
The Stanley Hotel
Stanley holding one of his violins . The sculpture was installed and dedicated on September 29 , 2016 . They used another hotel to film the outside shots and
the Stanley for inside shots . The Shining ( edit ) Cover of The Shining , first edition , 1977 On October 30 , 1974 , horror writer Stephen King and his wife
Tabitha spent one night at the Stanley Hotel during their one year of residency in Boulder , Colorado . They were driving through Estes Park as night approached
when they happened upon the Stanley Hotel . They decided to book a room and , upon checking in , discovered that they were the only overnight guests . `` They
were just getting ready to close for the season , and we found ourselves the only guests in the place -- with all those long , empty corridors . '' He and his
wife were served dinner in an empty dining room accompanied by canned orchestral music . `` Except for our table all the chairs were up on the tables . So the
music is echoing down the hall , and , I mean , it was like God had put me there to hear that and see those things . ''
</item 7>

<item 8>
The Stanley Hotel
The layout was also determined by air circulation . The window at the top of the grand stair provides a pleasant breeze across the lobby , French doors in the
state rooms open onto shaded verandas and the two curving staircases connecting the guest corridors prevent stagnant air in the upper floors . Although the
hotel was finally updated with central heating in 1983 , guests still depend on Rocky Mountain breezes for cooling in the summer . Also completed in 1983 , the
hotel 's service tunnel connects the basement level to the staff entrance . It is cut directly through the granite on which the hotel sits . Concert hall ( edit
) The concert hall , east of the hotel , was built by Stanley in 1909 with the assistance of Henry `` Lord Cornwallis '' Rogers , the same architect who
designed his summer cottage . According to popular legend , it was built as a gift for Flora Stanley who was an avid pianist despite her failing eyesight . The
interior is decorated in the same manner as the smaller music room and somewhat resembles that of the Boston Symphony Hall ( McKim , Mead & White , 1900 ) with
which the Stanleys may have been familiar .
</item 8>

<item 9>
The Stanley Hotel
Famous guests ( edit ) The Stanley Hotel has hosted the following persons of note : 1934 - Erich Fromm , the German psychoanalyst 1936 - Gov. Alf Landon ( R ,
Kansas ) : opponent to Franklin Delano Roosevelt 's re-election 1974 - Stephen King , author who was inspired to write The Shining from his stay in room 217
1976 - Bob Dylan & Joan Baez , classic rock icons during the Rolling Thunder Revue tour 1994 - HM Emperor Akihito of Japan with consort and crown prince , on a
state visit to the US Ownership History ( edit ) 1908 - 26 - Freelan Oscar Stanley 1926 - 29 - The Stanley Corporation 1929 - 30 - Freelan Oscar Stanley 1930 -
?
</item 9>

<item 10>
The Stanley Hotel
album.rmnp100.com . Retrieved 14 October 2017 . External links ( edit ) Official Website Stanley Hotel National Register Nomination Rocky Mountain National Park
Attractions Alpine Visitor Center Alpine Tundra Research Beaver Meadows Visitor Center Agnes Vaille Shelter Dutchtown ( ghost town ) Fall River Pass Horseshoe
Park Kawuneeche Valley Lulu City ( ghost town ) Lumpy Ridge Middle Park Milner Pass ( Continental Divide ) Moraine Park Museum and Amphitheater Petit Grepon (
spire ) Upper Beaver Meadows Wild Basin Peaks Chief Cheley Peak Fairchild Mountain Hagues Peak Hallett Peak Longs Peak Mount Chiquita Mount Ida Mount Julian
Mount Alice Mount Meeker Mummy Mountain Mummy Range Never Summer Mountains Flattop Mountain Lean Mountain Mount Richthofen Static Peak Taylor Peak Twin Sisters
Peaks Ypsilon Mountain Hiking trails and technical climbs Hiking trails Bear Lake Bierstadt Lake Continental Divide Trail East Inlet Trail East Longs Peak Trail
-- Longs Peak Trail -- Keyhole Route -- Shelf Trail Fern Lake Trail Flattop Mountain Trail Lake Haiyaha Trail Lost Lake Trail Shadow Mountain Trail Thunder Lake
Trail - Bluebird Lake Trail Upper Beaver Meadows Technical climbs Casual Route Northcutt - Carter
</item 10>

<item 11>
The Stanley Hotel
Main building ( edit ) The floor plan of the main hotel building was laid out to accommodate the various activities popular with the American upper class at the
turn of the twentieth century and the spaces are decorated accordingly . The music room , for instance , with its cream - colored walls ( originally green and
white ) , large windows and fine , classical plaster - work was designed for letter - writing during the day and chamber music at night - cultured pursuits
perceived as feminine . On the other hand , the smoking lounge ( today the Piñon Room ) and adjoining billiard room , with their dark stained - wood elements
and granite fireplace were designated for enjoyment by male guests . Stanley himself , having been raised in a Protestant household in the tee - totaling State
of Maine and having recovered from a serious lung disease , did not smoke cigars or drink alcohol , but these were essential after - dinner activities for most
men at the time . Billiards , however , was among Stanley 's most cherished pastimes . The layout was also determined by air circulation .
</item 11>

<item 12>
The Stanley Hotel
The buildings were designed by F.O. Stanley with the professional assistance of Denver architect T. Robert Wieger , Henry `` Lord Cornwallis '' Rogers , and
contractor Frank Kirchoff . The site was chosen for its vantage overlooking the Estes valley and Long 's Peak within the National Park . The main building is a
steel - frame structure with wood cladding resting upon a granite masonry foundation . Wood for flooring , clapboarding and finishing was brought from Kirchoff
's Denver Lumberyard and the Bluff City Lumber Company of Pine Bluff , Arkansas . The Griffith sawmill near Bierstadt Lake and Stanley 's own Hidden Valley
lumber operation , located in the future national park , supplied framing material . The materials were brought to Lyons , Colorado by rail and thence to Estes
Park by mule - drawn wagon . Simultaneously , Stanley oversaw the construction of a hydroelectric power plant which brought electricity to Estes Park for the
first time in 1909 . Stanley claimed that his hotel was the first to be powered entirely by electricity from the lighting to the kitchens . Water was supplied
by the Black Canyon Creek which was dammed in 1906 .
</item 12>

<item 13>
The Green Mile (novel)
Right Number '' ( 1987 ) Golden Years ( 1991 ) The Stand ( 1994 ) The Shining ( 1997 ) `` Chinga '' ( 1998 ) Storm of the Century ( 1999 ) Rose Red ( 2002 )
Kingdom Hospital ( 2004 ) Desperation ( 2006 ) `` Heads Will Roll '' ( 2014 ) Comics Heroes for Hope ( 1985 ) American Vampire ( 2010 ) Musical collaborations
Michael Jackson 's Ghosts ( 1997 ) Black Ribbons ( 2010 ) Ghost Brothers of Darkland County ( 2012 ) Anthologies edited The Best American Short Stories 2007 (
2007 ) Six Scary Stories ( 2016 ) Worlds and concepts Fictional locations of Maine Jerusalem 's Lot Castle Rock Derry Fictional books Multiverse All - World
Dollar Baby Related articles List of adaptations Books about Stephen King Rock Bottom Remainders Philtrum Press Six Stories Stephen King Goes to the Movies
Charlie the Choo - Choo Hearts in Suspension Tabitha King Joe Hill Owen King Book Retrieved from `` https://en.wikipedia.org/w/index.
</item 13>

<item 14>
The Stanley Hotel
- Roe Emery Maurice L. Albertson , Civil Engineer at CSU Maxwell Abbell , Chicago real estate investor 1995 -- present - Grand Heritage Hotel Group See also (
edit ) Freelan Oscar Stanley The Shining ( novel ) The Shining ( film ) The Shining ( miniseries ) Colonial Revival Architecture Estes Park , CO National
Register of Historic Places listings in Larimer County , Colorado References ( edit ) ^ Jump up to : National Park Service ( 2008 - 04 - 15 ) . `` National
Register Information System '' . National Register of Historic Places . National Park Service . ^ Jump up to : `` Rocky Mountain Legends '' .
LegendsOfAmerica.com . Missing or empty url = ( help ) ; access - date = requires url = ( help ) ^ Jump up to : `` Rocky Mountain National Park - Culture '' .
US-Parks.com . Retrieved 2007 - 05 - 10 . Jump up ^ Turkewitz , Julie ( 3 September 2015 ) . `` Hotel That Inspired ' The Shining ' Builds on Its Eerie Appeal
'' . New York Times . Retrieved 17 September 2015 .
</item 14>

<item 15>
The Stanley Hotel
Mile High Cinema . Retrieved 19 February 2013 . Jump up ^ Walker , Chris ( 15 November 2016 ) . `` Stanley Hotel Cancels 2017 Horror Film Fest ; Film Center
Director Resigns '' . Westword . Retrieved 27 March 2017 . Jump up ^ `` Haunted Hotel History '' . www.stanleyhotel.com . Jump up ^ `` Stanley Ghost Stories
Shine with Authenticity '' . www.stanleyhotel.com . Jump up ^ McCarthy , Sky ( 14 April 2016 ) . `` Stanley Hotel guest captures creepy figure in lobby '' . Fox
News . Jump up ^ `` Hotel Tours Estes Park Colorado Tours The Stanley Hotel '' . www.stanleyhotel.com . Jump up ^ `` UPDATED : Haunted Stanley Hotel Suspends
Ghost Hunts '' . Jump up ^ `` The Stanley Hotel : Season 2 , Episode 22 '' . Syfy . Jump up ^ `` Best of the Stanley Hotel : Season 3 , Episode 5 '' . Syfy .
Jump up ^ `` Stanley Hotel - Ghost Adventures - TravelChannel.com '' . Travel Channel .
</item 15>

<item 16>
The Stanley Hotel
That night , according to King , `` I dreamed of my three - year - old son running through the corridors , looking back over his shoulder , eyes wide ,
screaming . He was being chased by a fire - hose . I woke up with a tremendous jerk , sweating all over , within an inch of falling out of bed . I got up , lit
a cigarette , sat in a chair looking out the window at the Rockies , and by the time the cigarette was done , I had the bones of The Shining firmly set in my
mind . '' The Shining was published in 1977 and became the third great success of King 's career after Carrie and ' Salem 's Lot . The Overlook Hotel - the
fictional hotel in King 's book inspired by the Stanley - is an evil entity haunted by its many victims . Room 217 of the Overlook features prominently in the
novel , having been the room where King spent the night at the Stanley . This is the room on the second floor in the center of the west wing with a balcony
overlooking the south terrace . Room 217 remains the hotel 's most requested accommodation .
</item 16>

<item 17>
The Stanley Hotel
New York Times . Retrieved 17 September 2015 . ^ Jump up to : Beahm , George ( September 1998 ) . Stephen King from A to Z : An Encyclopedia of His Life and
Work . Andrews McMeel Publishing . ISBN 9780836269147 . Jump up ^ `` The Stephen King Companion '' Beahm , George Andrews McMeel press 1989 Jump up ^ `` Stephen
King Country '' Beahm , George Running Press 1999 Jump up ^ Vvdailypress.com Archived October 18 , 2006 , at the Wayback Machine . Jump up ^ `` Stephen King :
America 's Best Loved Boogeyman '' Beahm , George Andrews McMeel Press 1998 Jump up ^ `` Stanley Hotel Ghost Story '' . Allstays.com . Retrieved 2007 - 05 - 09
. Jump up ^ McHargue , Brad . `` Inaugural Stanley Film Festival to Showcase Independent Horror Cinema May 2 -- 5 at the Stanley Hotel '' . Mile High Cinema .
Retrieved 19 February 2013 .
</item 17>

<item 18>
The Green Mile (novel)
Jump up ^ `` BBC -- The Big Read '' . BBC . April 2003 , Retrieved 24 August 2017 Stephen King Bibliography Short fiction Unpublished and uncollected Awards and
nominations Novels Carrie ( 1974 ) ' Salem 's Lot ( 1975 ) The Shining ( 1977 ) The Stand ( 1978 ) The Dead Zone ( 1979 ) Firestarter ( 1980 ) Cujo ( 1981 )
Christine ( 1983 ) Pet Sematary ( 1983 ) Cycle of the Werewolf ( 1983 ) The Talisman ( 1984 ) It ( 1986 ) The Eyes of the Dragon ( 1987 ) Misery ( 1987 ) The
Tommyknockers ( 1987 ) The Dark Half ( 1989 ) Needful Things ( 1991 ) Gerald 's Game ( 1992 ) Dolores Claiborne ( 1992 ) Insomnia ( 1994 ) Rose Madder ( 1995 )
The Green Mile ( 1996 ) Desperation ( 1996 ) Bag of Bones ( 1998 ) The Girl Who Loved Tom Gordon ( 1999 ) The Plant ( 2000 ;
</item 18>

<item 19>
The Stanley Hotel
The hotel was not equipped with heat until 1983 and closed for the winter every year . The presence of the hotel and Stanley 's own involvement greatly
contributed to the growth of Estes Park ( incorporated in 1917 ) and the creation of the Rocky Mountain National Park ( established in 1915 ) . Stanley operated
the hotel almost as a pastime remarking once that he spent more money than he made each summer . In 1926 , he sold the Stanley to a private company incorporated
for the sole purpose of running it . The venture failed and , in 1929 , Stanley purchased his property out of foreclosure selling it again , in 1930 , to fellow
auto and hotel magnate Roe Emery of Denver . During Emery 's tenure as owner , the structures were painted white inside and out and most of the original electro
- gas fixtures were replaced . Gallery ( edit ) June 2008 February 2011 South elevation Lobby looking east Music Room looking south Architecture ( edit ) The
Stanley Hotel National Register Historic District contains eleven contributing buildings including the main hotel , a concert hall , carriage house and The
Lodge , a smaller bed - and - breakfast originally called Stanley Manor .
</item 19>

<item 20>
The Stanley Hotel
Approximately five miles from the entrance to Rocky Mountain National Park , the Stanley offers panoramic views of Lake Estes , the Rockies and especially Long
's Peak . It was built by Freelan Oscar Stanley of Stanley Steamer fame and opened on July 4 , 1909 , catering to the American upper class at the turn of the
century . The hotel and its surrounding structures are listed on the National Register of Historic Places . The Stanley Hotel hosted the horror novelist Stephen
King , serving as inspiration for the Overlook Hotel in his 1977 bestseller The Shining and its 1980 film adaption of the same name , as well as the location
for the 1997 miniseries . Today , it includes a restaurant , spa , and bed - and - breakfast and provides guided tours which feature the history and alleged
paranormal activity of the site .
</item 20>
=== END ITEM id=ba4818ee2a08a79d ===
